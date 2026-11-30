param([int64]$WindowHandle, [string]$Match = "", [string]$MatchUrl = "", [int]$Activate = -1, [switch]$Stream)
# 列出（并可按条件切换）一个 Chrome 窗口里的全部标签页。
# 只用 UI Automation：不装插件、不改启动参数，也不靠 Ctrl+Tab 盲轮询。
# 支持 -Stream 常驻模式（复用 .NET UIA 运行时，将 2.7s 冷启动降到 ~0.05s）。
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

$AE = [System.Windows.Automation.AutomationElement]
$CT = [System.Windows.Automation.ControlType]
$Scope = [System.Windows.Automation.TreeScope]
$ValueProperty = [System.Windows.Automation.ValuePattern]::ValueProperty
$SelPattern = [System.Windows.Automation.SelectionItemPattern]::Pattern
$SelIsSelectedProp = [System.Windows.Automation.SelectionItemPattern]::IsSelectedProperty

$tabCacheReq = [System.Windows.Automation.CacheRequest]::new()
$tabCacheReq.TreeScope = $Scope::Children
$tabCacheReq.Add($AE::ControlTypeProperty)
$tabCacheReq.Add($AE::NameProperty)
$tabCacheReq.Add($AE::BoundingRectangleProperty)
$tabCacheReq.Add($SelPattern)
$tabCacheReq.Add($SelIsSelectedProp)

function Condition($type) {
    [System.Windows.Automation.PropertyCondition]::new($AE::ControlTypeProperty, $type)
}

function Read-Document($root) {
    $doc = $root.FindFirst($Scope::Descendants, (Condition $CT::Document))
    if (-not $doc) { return @{ title = ''; url = '' } }
    return @{
        title = [string]$doc.Current.Name
        url   = [string]$doc.GetCurrentPropertyValue($ValueProperty)
    }
}

function Select-Tab($element) {
    $pattern = [System.Windows.Automation.SelectionItemPattern]$element.GetCurrentPattern($SelPattern)
    $pattern.Select()
}

function Wait-Document($root, $previousUrl, $name, $timeoutMs = 1600) {
    # 切过去之后地址栏不会立刻更新。只要标题对上了，或者网址确实变了，就算好了；
    # 否则干脆等满超时 —— 每次固定睡 1.6 秒会让"扫 16 个标签"变成半分钟。
    $deadline = (Get-Date).AddMilliseconds($timeoutMs)
    do {
        Start-Sleep -Milliseconds 120
        $doc = Read-Document $root
        if ($doc.url -and ($doc.title -eq $name -or $doc.url -ne $previousUrl)) { return $doc }
    } while ((Get-Date) -lt $deadline)
    return (Read-Document $root)
}

function Read-TabsFast([int64]$Handle) {
    $window = $AE::FromHandle([intptr]$Handle)
    $strip = $window.FindFirst($Scope::Descendants, (Condition $CT::Tab))
    $tabs = @()
    $selectedIndex = -1
    if ($strip) {
        $tabScope = $tabCacheReq.Activate()
        try {
            $items = $strip.FindAll($Scope::Children, [System.Windows.Automation.Condition]::TrueCondition)
        } finally {
            $tabScope.Dispose()
        }
        $index = 0
        foreach ($item in $items) {
            try {
                if ($item.Cached.ControlType -ne $CT::TabItem) { continue }
                $isSelected = $false
                try {
                    $isSelected = [bool]$item.GetCachedPropertyValue($SelIsSelectedProp, $true)
                } catch { }
                if ($isSelected) { $selectedIndex = $index }
                $tb = $item.Cached.BoundingRectangle
                $tcx = 0
                $tcy = 0
                if (-not $tb.IsEmpty -and $tb.Width -gt 10 -and $tb.Height -gt 6) {
                    $tcx = [int]($tb.X + $tb.Width * 0.35)
                    $tcy = [int]($tb.Y + $tb.Height * 0.5)
                }
                $tabs += [ordered]@{
                    index    = $index
                    name     = [string]$item.Cached.Name
                    selected = $isSelected
                    cx       = $tcx
                    cy       = $tcy
                }
                $index++
            } catch { }
        }
    }
    $out = [ordered]@{
        window        = [string]$window.Current.Name
        tabs          = $tabs
        selectedIndex = $selectedIndex
        active        = [ordered]@{ title = ''; url = '' }
        matched       = $null
    }
    return ($out | ConvertTo-Json -Depth 5 -Compress)
}

if ($Stream) {
    while ($null -ne ($line = [Console]::ReadLine())) {
        try {
            if ($line -match '^(?:LIST\s+)?(\d+)\s*$') {
                [Console]::WriteLine((Read-TabsFast ([int64]$Matches[1])))
            } else {
                [Console]::WriteLine('{}')
            }
        } catch {
            [Console]::WriteLine('{"error":"tabs_read_failed"}')
        }
    }
    exit 0
}

$window = $AE::FromHandle([intptr]$WindowHandle)
$strip = $window.FindFirst($Scope::Descendants, (Condition $CT::Tab))
$elements = @()
$tabs = @()
$selectedIndex = -1
if ($strip) {
    $items = $strip.FindAll($Scope::Children, [System.Windows.Automation.Condition]::TrueCondition)
    $index = 0
    foreach ($item in $items) {
        if ($item.Current.ControlType -ne $CT::TabItem) { continue }
        $isSelected = $false
        try {
            $pattern = [System.Windows.Automation.SelectionItemPattern]$item.GetCurrentPattern(
                [System.Windows.Automation.SelectionItemPattern]::Pattern)
            $isSelected = [bool]$pattern.Current.IsSelected
        } catch { }
        if ($isSelected) { $selectedIndex = $index }
        $tb = $item.Current.BoundingRectangle
        $tcx = 0
        $tcy = 0
        if (-not $tb.IsEmpty -and $tb.Width -gt 10 -and $tb.Height -gt 6) {
            $tcx = [int]($tb.X + $tb.Width * 0.35)
            $tcy = [int]($tb.Y + $tb.Height * 0.5)
        }
        $elements += $item
        $tabs += [ordered]@{
            index    = $index
            name     = [string]$item.Current.Name
            selected = $isSelected
            cx       = $tcx
            cy       = $tcy
        }
        $index++
    }
}

$matched = $null
$before = (Read-Document $window).url
$needle = ''
if ($MatchUrl) { $needle = $MatchUrl.ToLowerInvariant() }

# 1) 当前标签页已经是要找的那一页：不切走。
#    这一条必须排在"按标题匹配"前面 —— NodeSeek 首页那个标签叫 NodeSeek，
#    而用户真正停留的「情报版块」标题里没有站名，先按标题就会把页面切走。
if ($needle -and $selectedIndex -ge 0 -and $before -and $before.ToLowerInvariant().Contains($needle)) {
    $matched = [ordered]@{
        index = $selectedIndex
        name  = $tabs[$selectedIndex].name
        url   = $before
        title = $tabs[$selectedIndex].name
    }
}

$target = -1
if (-not $matched -and $Match) {
    for ($i = 0; $i -lt $tabs.Count; $i++) {
        if ($tabs[$i].name -like "*$Match*") { $target = $i; break }
    }
}
if (-not $matched -and $target -lt 0 -and $Activate -ge 0 -and $Activate -lt $tabs.Count) { $target = $Activate }

if (-not $matched -and $target -ge 0 -and $target -lt $elements.Count) {
    Select-Tab $elements[$target]
    $doc = Wait-Document $window $before $tabs[$target].name
    $matched = [ordered]@{
        index = $target
        name  = $tabs[$target].name
        url   = $doc.url
        title = $doc.title
    }
}
if (-not $matched -and $needle) {
    # 标题里没有站名（NodeSeek 的「情报版块」就是这样）。逐页读地址栏，
    # 找到就停；全都不匹配就把原来的标签页放回去，别把用户的浏览器翻乱。
    $limit = [Math]::Min($elements.Count, 16)
    $current = $before
    for ($i = 0; -not $matched -and $i -lt $limit; $i++) {
        if ($i -eq $selectedIndex) { continue }
        Select-Tab $elements[$i]
        $doc = Wait-Document $window $current $tabs[$i].name 700
        if (-not $doc.url) { continue }
        $current = $doc.url
        if ($doc.url.ToLowerInvariant().Contains($needle)) {
            $matched = [ordered]@{
                index = $i
                name  = $tabs[$i].name
                url   = $doc.url
                title = $doc.title
            }
            break
        }
    }
    if (-not $matched -and $selectedIndex -ge 0 -and $selectedIndex -lt $elements.Count) {
        Select-Tab $elements[$selectedIndex]
    }
}

$active = Read-Document $window
[ordered]@{
    window        = [string]$window.Current.Name
    tabs          = $tabs
    selectedIndex = $selectedIndex
    active        = [ordered]@{ title = $active.title; url = $active.url }
    matched       = $matched
} | ConvertTo-Json -Depth 5 -Compress
