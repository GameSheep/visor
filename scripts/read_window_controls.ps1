param([int64]$WindowHandle, [switch]$Stream)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

# Copied & adapted from Microsoft UFO (ufo/automator/ui_control/inspector.py):
# Batched UIA CacheRequest + FindAllBuildCache fetches interactive controls across ANY Windows app in ~40-120ms!
$scope = [System.Windows.Automation.TreeScope]::Descendants
$notOffscreen = [System.Windows.Automation.PropertyCondition]::new(
    [System.Windows.Automation.AutomationElement]::IsOffscreenProperty, $false)
$isEnabled = [System.Windows.Automation.PropertyCondition]::new(
    [System.Windows.Automation.AutomationElement]::IsEnabledProperty, $true)

$interactiveTypes = @(
    [System.Windows.Automation.ControlType]::Button,
    [System.Windows.Automation.ControlType]::Edit,
    [System.Windows.Automation.ControlType]::Hyperlink,
    [System.Windows.Automation.ControlType]::ListItem,
    [System.Windows.Automation.ControlType]::MenuItem,
    [System.Windows.Automation.ControlType]::TabItem,
    [System.Windows.Automation.ControlType]::CheckBox,
    [System.Windows.Automation.ControlType]::ComboBox,
    [System.Windows.Automation.ControlType]::TreeItem,
    [System.Windows.Automation.ControlType]::RadioButton
)
$typeConds = @()
foreach ($ct in $interactiveTypes) {
    $typeConds += [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty, $ct)
}
$anyInteractive = [System.Windows.Automation.OrCondition]::new([System.Windows.Automation.Condition[]]$typeConds)
$filterCond = [System.Windows.Automation.AndCondition]::new(
    [System.Windows.Automation.Condition[]]@($anyInteractive, $notOffscreen, $isEnabled))

$cacheReq = [System.Windows.Automation.CacheRequest]::new()
$cacheReq.TreeScope = [System.Windows.Automation.TreeScope]::Element
$cacheReq.Add([System.Windows.Automation.AutomationElement]::NameProperty)
$cacheReq.Add([System.Windows.Automation.AutomationElement]::ControlTypeProperty)
$cacheReq.Add([System.Windows.Automation.AutomationElement]::BoundingRectangleProperty)
$cacheReq.Add([System.Windows.Automation.AutomationElement]::AutomationIdProperty)
$cacheReq.Add([System.Windows.Automation.ValuePattern]::ValueProperty)

function Read-Controls([int64]$Handle) {
    if ($Handle -le 0) { return '{"controls":[]}' }
    $window = [System.Windows.Automation.AutomationElement]::FromHandle([intptr]$Handle)
    if (!$window) { return '{"controls":[]}' }
    $winRect = $window.Current.BoundingRectangle
    $controls = @()
    $seen = @{}
    $idx = 0
    $cacheScope = $cacheReq.Activate()
    try {
        $found = $window.FindAll($scope, $filterCond)
        $limit = [Math]::Min($found.Count, 180)
        for ($i = 0; $i -lt $limit; $i++) {
            try {
                $el = $found[$i]
                $name = ([string]$el.Cached.Name).Trim()
                $ctName = ([string]$el.Cached.ControlType.ProgrammaticName) -replace '^ControlType\.', ''
                $rect = $el.Cached.BoundingRectangle
                if ($rect.IsEmpty -or $rect.Width -lt 6 -or $rect.Height -lt 6) { continue }
                if (!$winRect.IsEmpty) {
                    if ($rect.Right -lt $winRect.Left -or $rect.Left -gt $winRect.Right -or
                        $rect.Bottom -lt $winRect.Top -or $rect.Top -gt $winRect.Bottom) { continue }
                }
                if (!$name -and $ctName -ne 'Edit') { continue }
                $cx = [int]($rect.X + $rect.Width / 2)
                $cy = [int]($rect.Y + $rect.Height / 2)
                $dedupKey = "$ctName|$name|$cx|$cy"
                if ($seen.ContainsKey($dedupKey)) { continue }
                $seen[$dedupKey] = $true
                $val = ""
                if ($ctName -eq 'Edit') {
                    try {
                        $rawVal = $el.GetCachedPropertyValue([System.Windows.Automation.ValuePattern]::ValueProperty, $true)
                        if ($rawVal -is [string]) { $val = $rawVal }
                    } catch { }
                }
                $idx += 1
                $controls += [ordered]@{
                    id = $idx
                    type = $ctName
                    name = $(if ($name) { $name.Substring(0, [Math]::Min($name.Length, 48)) } else { $ctName })
                    value = $(if ($val) { $val.Substring(0, [Math]::Min($val.Length, 60)) } else { "" })
                    cx = $cx
                    cy = $cy
                    bbox = @([int]$rect.Left, [int]$rect.Top, [int]$rect.Right, [int]$rect.Bottom)
                }
                if ($controls.Count -ge 65) { break }
            } catch { }
        }
    } finally {
        $cacheScope.Dispose()
    }
    $out = [ordered]@{
        title = [string]$window.Current.Name
        controls = $controls
    }
    return ($out | ConvertTo-Json -Depth 4 -Compress)
}

if ($Stream) {
    while ($null -ne ($reqLine = [Console]::ReadLine())) {
        try {
            $h = [int64]$reqLine.Trim()
            [Console]::WriteLine((Read-Controls $h))
        } catch {
            [Console]::WriteLine('{"controls":[],"error":"uia_controls_failed"}')
        }
    }
} else {
    Read-Controls $WindowHandle
}
