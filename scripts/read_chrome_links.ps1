param([int64]$WindowHandle, [switch]$Stream, [switch]$Native)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
function Condition($type) {
    [System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::ControlTypeProperty, $type)
}
$scope = [System.Windows.Automation.TreeScope]::Descendants
$hyperlink = Condition ([System.Windows.Automation.ControlType]::Hyperlink)
$value = [System.Windows.Automation.ValuePattern]::ValueProperty
$visibleLink = [System.Windows.Automation.AndCondition]::new($hyperlink,
    [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::IsOffscreenProperty, $false))
$visibleEdit = [System.Windows.Automation.AndCondition]::new(
    (Condition ([System.Windows.Automation.ControlType]::Edit)),
    [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::IsOffscreenProperty, $false))

function Read-Page([int64]$Handle, [string]$Mode) {
    $Fast = ($Mode -eq "fast")
    $Light = ($Mode -eq "light")
    $window = [System.Windows.Automation.AutomationElement]::FromHandle([intptr]$Handle)
    $documents = $window.FindAll($scope, (Condition ([System.Windows.Automation.ControlType]::Document)))
    $pageTitle = $window.Current.Name -replace ' - Google Chrome$', ''
    $doc = $null
    foreach ($document in $documents) {
        if (!$document.Current.IsOffscreen -and $document.Current.Name -eq $pageTitle) {
            $doc = $document
            break
        }
    }
    if (!$doc -and $documents.Count -eq 1) { $doc = $documents[0] }
    if (!$doc -and $documents.Count -gt 1) {
        foreach ($document in $documents) {
            try {
                if (!$document.Current.IsOffscreen) {
                    $db = $document.Current.BoundingRectangle
                    if (!$db.IsEmpty -and $db.Width -ge 200 -and $db.Height -ge 150) {
                        $doc = $document
                        break
                    }
                }
            } catch { }
        }
    }
    if (!$doc) { return '{}' }
    $docUrl = $doc.GetCurrentPropertyValue($value)
    $viewport = $doc.Current.BoundingRectangle
    $isZhihu = ($docUrl -is [string] -and $docUrl -match '^https://(www\.)?zhihu\.com(/|$)')
    $questions = @(if ($isZhihu) {
        foreach ($link in $doc.FindAll($scope, $visibleLink)) {
            $url = $link.GetCurrentPropertyValue($value)
            if ($url -isnot [string] -or $url -notmatch '^https://(www\.)?zhihu\.com/question/[0-9]+(/answer/[0-9]+)?/?$') { continue }
            $current = $link.Current
            $bounds = $current.BoundingRectangle
            $parent = [System.Windows.Automation.TreeWalker]::ControlViewWalker.GetParent($link)
            $heading = $false
            for ($depth = 0; $parent -and $depth -lt 4; $depth++) {
                $roleProperty = [System.Windows.Automation.AutomationProperty]::LookupById(30101)
                $role = if ($roleProperty) { $parent.GetCurrentPropertyValue($roleProperty) }
                if ($role -eq "heading" -or $parent.Current.LocalizedControlType -match '^(标题|標題|heading|titre|Überschrift|encabezado|intestazione|cabeçalho|kop|見出し|제목|заголовок)$') {
                    $heading = $true
                    break
                }
                $parent = [System.Windows.Automation.TreeWalker]::ControlViewWalker.GetParent($parent)
            }
            if (!$heading) { continue }
            if ($current.Name -and !$bounds.IsEmpty -and  $bounds.Bottom -gt $viewport.Top -and
                 $bounds.Top -lt $viewport.Bottom -and $bounds.Right -gt $viewport.Left -and $bounds.Left -lt $viewport.Right) {
                @{title=$current.Name; url=$url; y=[int]$bounds.Top}
            }
        }
    })
    $page = [ordered]@{title=$doc.Current.Name;url=$docUrl;visible_questions=$questions;
        viewport=@([int]$viewport.X,[int]$viewport.Y,[int]$viewport.Width,[int]$viewport.Height)}
    if ($Fast) { return ($page | ConvertTo-Json -Depth 4 -Compress) }

    if (!$Light) {
        $textPattern = $null
        if ($doc.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern, [ref]$textPattern)) {
            $page["visible_text"] = (@($textPattern.GetVisibleRanges() | ForEach-Object { $_.GetText(8192) }) -join "`n")
            $docCap = if ($isZhihu) { 12000 } else { 64000 }
            $page["document_text"] = $textPattern.DocumentRange.GetText($docCap)
        }
    }
    $focusedInput = $null
    try {
        $focused = [System.Windows.Automation.AutomationElement]::FocusedElement
        # Chromium can expose a focused host pane globally while the renderer
        # reports keyboard focus on its editable child in this document.
        if (!$focused -or $focused.Current.ControlType -in @([System.Windows.Automation.ControlType]::Pane,
                                                           [System.Windows.Automation.ControlType]::Document)) {
            $focusedEdit = [System.Windows.Automation.AndCondition]::new(
                (Condition ([System.Windows.Automation.ControlType]::Edit)),
                [System.Windows.Automation.PropertyCondition]::new(
                    [System.Windows.Automation.AutomationElement]::HasKeyboardFocusProperty, $true))
            $focused = $doc.FindFirst($scope, $focusedEdit)
        }
        if ($focused -and $focused.Current.ControlType -eq [System.Windows.Automation.ControlType]::Edit -and
            $focused.Current.IsEnabled -and !$focused.Current.IsPassword -and !$focused.Current.IsOffscreen) {
            $valuePattern = $null
            if ($focused.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$valuePattern) -and
                !$valuePattern.Current.IsReadOnly) {
                $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
                $parent = $walker.GetParent($focused)
                while ($parent) {
                    if ($parent.Equals($doc)) {
                        $focusedInput = @{ name = [string]$focused.Current.Name; id = ($focused.GetRuntimeId() -join ".") }
                        break
                    }
                    $parent = $walker.GetParent($parent)
                }
            }
        }
    } catch {
        # A tab or its focused element can disappear while Chrome updates the tree.
    }
    $inputs = @()
    $edits = $doc.FindAll($scope, $visibleEdit)
    foreach ($ed in $edits) {
        try {
            $ec = $ed.Current
            if ($ec.IsOffscreen -or !$ec.IsEnabled -or $ec.IsPassword) { continue }
            $eb = $ec.BoundingRectangle
            if ($eb.IsEmpty -or $eb.Width -lt 24 -or $eb.Height -lt 12) { continue }
            # 真值：用来判断"框里已经有字"（决定要不要先 CTRL+A）和"粘贴后是否真的进去了"
            $val = ""
            try {
                $vp = $ed.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
                if ($vp) { $val = [string]$vp.Current.Value }
            } catch { }
            $inputs += @{
                name = ([string]$ec.Name)
                value = $val
                cx = [int]($eb.X + $eb.Width / 2)
                cy = [int]($eb.Y + $eb.Height / 2)
                x = [int]$eb.X
                y = [int]$eb.Y
                w = [int]$eb.Width
                h = [int]$eb.Height
            }
            if ($inputs.Count -ge 10) { break }
        } catch { }
    }
    $seen = @{}
    # Batched CacheRequest cuts 1,000+ cross-process COM roundtrips on heavy e-commerce pages (Taobao/JD)
    # down to a single UIA fetch (~2.5s -> ~0.25s) while capturing visible links accurately!
    $linkCache = [System.Windows.Automation.CacheRequest]::new()
    $linkCache.TreeScope = [System.Windows.Automation.TreeScope]::Element
    $linkCache.Add([System.Windows.Automation.AutomationElement]::NameProperty)
    $linkCache.Add([System.Windows.Automation.AutomationElement]::IsOffscreenProperty)
    $linkCache.Add([System.Windows.Automation.AutomationElement]::BoundingRectangleProperty)
    $linkCache.Add($value)
    $linkScope = $linkCache.Activate()
    try {
        $links = $doc.FindAll($scope, $visibleLink)
        if ($links.Count -eq 0 -and !$isZhihu) {
            $links = $doc.FindAll($scope, $hyperlink)
        }
    } finally {
        $linkScope.Dispose()
    }
    $items = @(foreach ($link in $links) {
        try {
            $lc = $link.Cached
            $name = $lc.Name
            $url = $link.GetCachedPropertyValue($value, $true)
            if ($name -and $url -is [string] -and !$seen.ContainsKey("$url|$name")) {
                $seen["$url|$name"] = $true
                $item = @{ name=$name; url=$url }
                if (!$lc.IsOffscreen) {
                    $lb = $lc.BoundingRectangle
                    if (!$lb.IsEmpty -and $lb.Width -ge 8 -and $lb.Height -ge 8) {
                        $item["cx"] = [int]($lb.X + $lb.Width / 2)
                        $item["cy"] = [int]($lb.Y + $lb.Height / 2)
                    }
                }
                $item
                $maxLinks = if ($Light) { 45 } else { 120 }
                if ($seen.Count -ge $maxLinks) { break }
            }
        } catch { }
    })
    $page["inputs"] = $inputs
    $page["links"] = $items
    $page["focused_input"] = $focusedInput
    $page | ConvertTo-Json -Depth 4 -Compress
}

if ($Native) {
    $window = [System.Windows.Automation.AutomationElement]::FromHandle([intptr]$WindowHandle)
    $field = [System.Windows.Automation.AutomationElement]::FocusedElement
    $element = $field
    $owned = $false
    while ($element) {
        if ($element.Equals($window)) { $owned = $true; break }
        $element = [System.Windows.Automation.TreeWalker]::RawViewWalker.GetParent($element)
    }
    if (!$owned -or $field.Current.IsPassword) { return '{}' }
    $read = $null
    $edit = $null
    $out = @{}
    if ($field.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$edit) -and !$edit.Current.IsReadOnly) {
        $out.focused_input = @{name=$field.Current.Name; id=($field.GetRuntimeId() -join ".")}
    }
    if ($field.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern,[ref]$read)) {
        $out.document_text = $read.DocumentRange.GetText(64000)
        $readonly = $read.DocumentRange.GetAttributeValue([System.Windows.Automation.TextPattern]::IsReadOnlyAttribute)
        if ($readonly -is [bool] -and !$readonly) {
            $out.focused_input = @{name=$field.Current.Name; id=($field.GetRuntimeId() -join ".")}
        }
    }
    return ($out | ConvertTo-Json -Depth 3 -Compress)
}
if ($Stream) {
    while ($null -ne ($requestLine = [Console]::ReadLine())) {
        try {
            if ($requestLine -match '^FULL\s+(\d+)$') {
                [Console]::WriteLine((Read-Page ([int64]$Matches[1]) "full"))
            } elseif ($requestLine -match '^LIGHT\s+(\d+)$') {
                [Console]::WriteLine((Read-Page ([int64]$Matches[1]) "light"))
            } else {
                [Console]::WriteLine((Read-Page ([int64]$requestLine) "fast"))
            }
        } catch { [Console]::WriteLine('{"error":"uia_read_failed"}') }
    }
} else {
    Read-Page $WindowHandle "full"
}
