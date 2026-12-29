-- Dual-compatible Vanilla 1.12.1 (Lua 5.0) + Classic Era 1.14.x (Lua 5.1, Interface 11402).
-- Zero memory reads: encodes exact game state into VisorField v3 ultra-slim top-center 2-row
-- RGB ribbon (13px tall, zero HP/MP overlap) plus an optional human-readable mini status bar.
-- On 1.14.x, protected combat/target/item slots automatically mount official Blizzard
-- SecureActionButtonTemplate macro overlays so hardware clicks never trigger ADDON_ACTION_BLOCKED.
local f = CreateFrame("Button","VisorFieldPanel",UIParent)
local size, rowGap = 8, 6
-- Consolidate rows, 1.12/1.14 compat shims, and mutable state in one table so Lua 5.0 closures
-- stay far below the 32-upvalue limit.
local VF = {
    isModern = (C_Map ~= nil and C_Map.GetBestMapForUnit ~= nil),
    mod = math.fmod or math.mod,
    cells = {},
    r0bits = {},
    legacyRows = {},
    legacyMode = false,
    hudVisible = true,
    v3Size = 5,
    v3Gap = 3,
    v3Cols = 69,
    v3RowA = {},
    v3RowB = {},
    v3Bits = {},
    secureBtns = {},
    secureDirty = true,
    lastX = 0,
    lastY = 0,
    lastHP = 100,
    lastMP = 0,
    lastLvl = 1,
    lastXP = 0,
    lastFreeSlots = 0,
    elapsed = 0,
    beat = false,
    nextMissionRead = 0,
    lastMissionTitle = nil,
    lastMapSync = 0,
    lastMode = nil,
    castingUntil = 0,
    errFacingUntil = 0,
    errRangeUntil = 0,
    errLosUntil = 0,
    attackArmedAt = 0,
    targetCastUntil = 0,
    deadSince = 0,
}
VF.truthy = function(v)
    return v == 1 or v == true
end
VF.glob = function(name)
    if _G and _G[name] ~= nil then return _G[name] end
    if getglobal then return getglobal(name) end
    return nil
end
VF.tlen = function(t)
    if not t then return 0 end
    if table.getn then return table.getn(t) end
    local n = 0
    while t[n + 1] ~= nil do n = n + 1 end
    return n
end
VF.setColor = function(tex, r, g, b, a)
    if not tex then return end
    if tex.SetColorTexture then
        tex:SetColorTexture(r, g, b, a or 1)
    elseif tex.SetTexture then
        tex:SetTexture(r, g, b, a or 1)
    end
end
VF.inLockdown = function()
    return (InCombatLockdown and InCombatLockdown()) and true or false
end
VF.numParty = function()
    if GetNumSubgroupMembers then return GetNumSubgroupMembers() or 0 end
    if GetNumPartyMembers then return GetNumPartyMembers() or 0 end
    return 0
end
VF.isTappedOther = function(unit)
    if UnitIsTapDenied then return UnitIsTapDenied(unit) and true or false end
    if UnitIsTapped and UnitIsTappedByPlayer then
        return (UnitIsTapped(unit) and not UnitIsTappedByPlayer(unit)) and true or false
    end
    return false
end
VF.unitPower = function(unit)
    if UnitPower then return UnitPower(unit) or 0 end
    if UnitMana then return UnitMana(unit) or 0 end
    return 0
end
VF.unitPowerMax = function(unit)
    if UnitPowerMax then return UnitPowerMax(unit) or 0 end
    if UnitManaMax then return UnitManaMax(unit) or 0 end
    return 0
end
VF.spellName = function(slot)
    if GetSpellBookItemName then return GetSpellBookItemName(slot, BOOKTYPE_SPELL) end
    if GetSpellName then return GetSpellName(slot, BOOKTYPE_SPELL) end
    return nil, nil
end
VF.chatOpen = function()
    if ChatEdit_GetActiveWindow and ChatEdit_GetActiveWindow() ~= nil then return true end
    local eb = VF.glob("ChatFrameEditBox") or VF.glob("ChatFrame1EditBox")
    return eb and eb.IsVisible and eb:IsVisible() and true or false
end
VF.bagSlots = function(bag)
    if C_Container and C_Container.GetContainerNumSlots then return C_Container.GetContainerNumSlots(bag) or 0 end
    if GetContainerNumSlots then return GetContainerNumSlots(bag) or 0 end
    return 0
end
VF.bagLink = function(bag, slot)
    if C_Container and C_Container.GetContainerItemLink then return C_Container.GetContainerItemLink(bag, slot) end
    if GetContainerItemLink then return GetContainerItemLink(bag, slot) end
    return nil
end
VF.bagInfo = function(bag, slot)
    if C_Container and C_Container.GetContainerItemInfo then
        local info = C_Container.GetContainerItemInfo(bag, slot)
        if info then return info.iconFileID, info.stackCount, info.isLocked end
        return nil, nil, nil
    end
    if GetContainerItemInfo then return GetContainerItemInfo(bag, slot) end
    return nil, nil, nil
end
VF.bagCooldown = function(bag, slot)
    if C_Container and C_Container.GetContainerItemCooldown then
        return C_Container.GetContainerItemCooldown(bag, slot)
    end
    if GetContainerItemCooldown then return GetContainerItemCooldown(bag, slot) end
    return 0, 0, 1
end
VF.useBagItem = function(bag, slot)
    if C_Container and C_Container.UseContainerItem then
        C_Container.UseContainerItem(bag, slot)
    elseif UseContainerItem then
        UseContainerItem(bag, slot)
    end
end
VF.topOffsetY = function()
    if VF.isModern then
        if CinderPanelDB and CinderPanelDB.position == "bottom" then
            return -2
        end
        local cp = VF.glob("CinderPanelBar") or VF.glob("CinderPanel")
        if cp and type(cp.room) == "number" and cp.room > 0 then
            return -(math.floor(cp.room) + 2)
        end
        if cp and cp.IsVisible and cp:IsVisible() and cp.GetHeight then
            local h = cp:GetHeight() or 28
            if cp.GetEffectiveScale and UIParent and UIParent.GetEffectiveScale then
                local us = UIParent:GetEffectiveScale()
                if us and us > 0 then h = h * (cp:GetEffectiveScale() / us) end
            end
            return -(math.floor(h) + 3)
        end
        if IsAddOnLoaded and IsAddOnLoaded("CinderPanel") then
            return -30
        end
    end
    return -2
end
VF.keepVisible = function()
    if not VF.isModern then return end
    if f and f.SetIgnoreParentAlpha then pcall(f.SetIgnoreParentAlpha, f, true) end
    if VF.hud and VF.hud.SetIgnoreParentAlpha then pcall(VF.hud.SetIgnoreParentAlpha, VF.hud, true) end
    if type(CleanScreenDB) == "table" then
        if type(CleanScreenDB.keep) ~= "table" then CleanScreenDB.keep = {} end
        local need = {"VisorFieldPanel", "VisorFieldMiniHUD"}
        for _, nm in ipairs(need) do
            local found = false
            for _, cur in ipairs(CleanScreenDB.keep) do
                if cur == nm then found = true; break end
            end
            if not found then table.insert(CleanScreenDB.keep, nm) end
        end
        -- Keep minimap visible while idle/drinking so visual heading & 2D minimap nav never go blind
        if CleanScreenDB.enabled then CleanScreenDB.keepMinimap = true end
    end
end
VF.rangeSpells = {
    "惩击","Smite","暗言术：痛","Shadow Word: Pain","火球术","Fireball","寒冰箭","Frostbolt",
    "暗影箭","Shadow Bolt","腐蚀术","Corruption","献祭","Immolate","闪电箭","Lightning Bolt",
    "愤怒","Wrath","月火术","Moonfire","奥术射击","Arcane Shot","毒蛇钉刺","Serpent Sting",
    "自动射击","Auto Shot","冲锋","Charge","审判","Judgement","飞镖","Throw","射击","Shoot",
}
VF.inRange28 = function(inM)
    if not UnitExists("target") or UnitIsDead("target") then return false end
    if inM then return true end
    if VF.truthy(CheckInteractDistance("target",4)) or VF.truthy(CheckInteractDistance("target",1)) then
        return true
    end
    if VF.isModern then
        if IsSpellInRange then
            for _, nm in ipairs(VF.rangeSpells) do
                if IsSpellInRange(nm, "target") == 1 then return true end
            end
        end
        if IsActionInRange then
            for slot=1,12 do
                local r = IsActionInRange(slot)
                if r == true or r == 1 then return true end
            end
        end
    end
    return false
end
VF.lastMobName = nil
VF.lastMobAt = 0
VF.lastRem = nil
VF.lastRemKey = nil
VF.learnedDrops = {}
VF.cqNpcIds = {}
VF.cqNpcTitle = nil
VF.autoGuideX, VF.autoGuideY = 0, 0
VF.mapBoundsCache = {}
VF.nextBuffSpell = nil
VF.nextBuffSelf = false
VF.combatBuffSpell = nil
VF.combatBuffSelf = false
VF.lastBuffMacroSpell = nil
VF.lastCombatBuffMacroSpell = nil
VF.meleeSpells = {
    "英勇打击","Heroic Strike","断筋","Hamstring","撕裂","Rend",
    "邪恶攻击","Sinister Strike","凿击","Gouge","背刺","Backstab",
    "猛禽一击","Raptor Strike","摔绊","Wing Clip","猫鼬撕咬","Mongoose Bite",
    "爪击","Claw","槌击","Maul",
}
VF.close10Spells = {
    "审判","Judgement","制裁之锤","Hammer of Justice",
}
VF.meleeItems5 = { 8149, 16114 }
VF.targetRangeTier = function()
    if not UnitExists("target") or UnitIsDead("target") then return 0, false end
    if VF.errorKind==2 and GetTime() < VF.errRangeUntil then
        if VF.truthy(CheckInteractDistance("target",3)) or VF.truthy(CheckInteractDistance("target",2)) then
            return 2, true
        end
        if VF.inRange28(false) then return 1, true end
        return 0, true
    end
    local known5 = false
    if VF.isModern and IsSpellInRange then
        for _, nm in ipairs(VF.meleeSpells) do
            local r = IsSpellInRange(nm, "target")
            if r == 1 or r == true then
                if VF.truthy(CheckInteractDistance("target",4)) or not VF.truthy(CheckInteractDistance("player",4)) then
                    return 3, true
                end
            elseif r == 0 or r == false then
                known5 = true
            end
        end
    end
    if VF.isModern and IsItemInRange then
        for _, iid in ipairs(VF.meleeItems5) do
            local r = IsItemInRange(iid, "target")
            if r == 1 or r == true then
                if VF.truthy(CheckInteractDistance("target",3)) or not VF.truthy(CheckInteractDistance("player",4)) then
                    return 3, true
                end
            elseif r == 0 or r == false then
                known5 = true
            end
        end
    end
    if not VF.isModern then
        local r2 = IsActionInRange(2)
        if r2 ~= nil then
            if VF.truthy(r2) then return 3, true end
            known5 = true
        end
    end
    if VF.truthy(CheckInteractDistance("target",3)) or VF.truthy(CheckInteractDistance("target",2)) then
        return 2, known5
    end
    if VF.isModern and IsSpellInRange then
        for _, nm in ipairs(VF.close10Spells) do
            if IsSpellInRange(nm, "target") == 1 then return 2, known5 end
        end
    end
    if VF.inRange28(false) then return 1, known5 end
    return 0, known5
end
VF.npcIdFromGUID = function(guid)
    if type(guid) ~= "string" then return nil end
    local _, _, kind, id = string.find(guid, "^(%a+)%-%d+%-%d+%-%d+%-%d+%-(%d+)%-")
    if (kind == "Creature" or kind == "Vehicle") and id then
        return tonumber(id)
    end
    return nil
end
VF.mapBounds = function(mapID)
    if not mapID or not C_Map or not C_Map.GetWorldPosFromMapPos then return nil end
    local cached = VF.mapBoundsCache[mapID]
    if cached ~= nil then return cached or nil end
    local res = false
    if CreateVector2D then
        local ok, contA, vecA = pcall(C_Map.GetWorldPosFromMapPos, mapID, CreateVector2D(0, 0))
        local okB, contB, vecB = pcall(C_Map.GetWorldPosFromMapPos, mapID, CreateVector2D(0.5, 0.5))
        if ok and okB and contA and contB == contA and vecA and vecB then
            local top, left = vecA:GetXY()
            local midN, midW = vecB:GetXY()
            local h, w = (top - midN) * 2, (left - midW) * 2
            if w ~= 0 and h ~= 0 then
                res = { cont = contA, left = left, top = top, w = w, h = h }
            end
        end
    end
    VF.mapBoundsCache[mapID] = res
    return res or nil
end
VF.worldToMap = function(cont, wx, wy)
    if not VF.isModern or not C_Map or not C_Map.GetBestMapForUnit then return nil, nil end
    local mapID = C_Map.GetBestMapForUnit("player")
    local m = VF.mapBounds(mapID)
    if not m or m.cont ~= cont or not wx or not wy then return nil, nil end
    local mx, my = (m.left - wy) / m.w, (m.top - wx) / m.h
    if mx < 0 or mx > 1 or my < 0 or my > 1 then return nil, nil end
    return mx, my
end
VF.compassDirs = {
    north = { 1, 0 }, south = { -1, 0 }, east = { 0, -1 }, west = { 0, 1 },
    northeast = { 0.707, -0.707 }, northwest = { 0.707, 0.707 },
    southeast = { -0.707, -0.707 }, southwest = { -0.707, 0.707 },
}
VF.scanCinderQuest = function(turninReady, curTitle)
    if not VF.isModern then return end
    if curTitle ~= VF.cqNpcTitle then
        VF.cqNpcIds = {}
        VF.cqNpcTitle = curTitle
    end
    VF.autoGuideX, VF.autoGuideY = 0, 0
    if not Minimap or not Minimap.GetChildren or not UnitPosition then return end
    local pn, pw, _, inst = UnitPosition("player")
    if not pn or not pw then return end
    local bestTurn, bestTurnD = nil, nil
    local objPts = {}
    local ok, children = pcall(function() return { Minimap:GetChildren() } end)
    if ok and type(children) == "table" then
        for _, pin in ipairs(children) do
            if pin and pin.IsShown and pin:IsShown() and type(pin.pt) == "table" then
                local pt = pin.pt
                if not pt.done then
                    if (pt.kind == "kill" or pt.kind == "loot") and type(pt.id) == "number" then
                        VF.cqNpcIds[pt.id] = true
                    end
                    if pt.cont == inst and type(pt.wx) == "number" and type(pt.wy) == "number" then
                        local dn, dw = pt.wx - pn, pt.wy - pw
                        local d2 = dn * dn + dw * dw
                        if pt.kind == "turnin" then
                            if not bestTurnD or d2 < bestTurnD then
                                bestTurn, bestTurnD = pt, d2
                            end
                        else
                            table.insert(objPts, { pt = pt, d2 = d2 })
                        end
                    end
                end
            end
        end
    end
    -- For objective dots ("密密麻麻的小点"), prefer the densest cluster centroid over a single
    -- isolated outlier dot behind a wall (35 yd neighbor radius, gentle distance tie-break).
    local bestObj, bestObjScore = nil, nil
    for _, a in ipairs(objPts) do
        local cnt = 0
        for _, b in ipairs(objPts) do
            local dx, dy = a.pt.wx - b.pt.wx, a.pt.wy - b.pt.wy
            if dx * dx + dy * dy <= 1225 then cnt = cnt + 1 end
        end
        local score = cnt * 100 - math.sqrt(a.d2)
        if not bestObjScore or score > bestObjScore then
            bestObj, bestObjScore = a.pt, score
        end
    end
    local pick = (turninReady and bestTurn) or bestObj or bestTurn
    if pick then
        local mx, my = VF.worldToMap(pick.cont, pick.wx, pick.wy)
        if mx and my then
            VF.autoGuideX = math.floor(mx * 4095 + 0.5)
            VF.autoGuideY = math.floor(my * 4095 + 0.5)
            return
        end
    end
    -- Fallback for distant quests outside minimap radius: read CinderQuestTracker compass line ("180 yd south").
    local trk = VF.glob("CinderQuestTracker")
    if trk and trk.IsShown and trk:IsShown() and trk.GetRegions then
        local okR, regs = pcall(function() return { trk:GetRegions() } end)
        if okR and type(regs) == "table" then
            for _, reg in ipairs(regs) do
                if reg and reg.GetText and reg.IsShown and reg:IsShown() then
                    local txt = reg:GetText()
                    if type(txt) == "string" then
                        local _, _, ydStr, dirStr = string.find(string.lower(txt), "(%d+)%s+yd%s+(%a+)")
                        local yd = ydStr and tonumber(ydStr) or nil
                        local vec = dirStr and VF.compassDirs[dirStr] or nil
                        if yd and yd >= 12 and vec then
                            local stepYd = math.min(yd, 55)
                            local mx, my = VF.worldToMap(inst, pn + vec[1] * stepYd, pw + vec[2] * stepYd)
                            if mx and my then
                                VF.autoGuideX = math.floor(mx * 4095 + 0.5)
                                VF.autoGuideY = math.floor(my * 4095 + 0.5)
                                return
                            end
                        end
                    end
                end
            end
        end
    end
end
VF.classBuffGroups = {
    PALADIN = {
        { names={"惩戒光环","Retribution Aura","虔诚光环","Devotion Aura"}, tex={"Spell_Holy_AuraOfLight","Spell_Holy_DevotionAura","Spell_Holy_MindSooth","Spell_Fire_SealOfFire","Spell_Frost_WizardMark","Spell_Shadow_SealOfKings"}, lead=0, isAura=true, minMana=0, selfTarget=false, inCombat=false },
        { names={"力量祝福","Blessing of Might","王者祝福","Blessing of Kings","智慧祝福","Blessing of Wisdom"}, tex={"Spell_Holy_FistOfJustice","Spell_Magic_MageArmor","Spell_Holy_SealOfWisdom"}, lead=25, minMana=20, selfTarget=true, inCombat=false },
        { names={"命令圣印","Seal of Command","正义圣印","Seal of Righteousness"}, tex={"Ability_Warrior_InnerRage","Ability_ThunderBolt"}, lead=5, combatLead=4, minMana=20, combatMana=12, selfTarget=false, inCombat=true },
    },
    PRIEST = {
        { names={"真言术：韧","Power Word: Fortitude"}, tex={"Spell_Holy_WordFortitude"}, lead=45, minMana=25, selfTarget=true, inCombat=false },
        { names={"心灵之火","Inner Fire"}, tex={"Spell_Holy_InnerFire"}, lead=25, combatLead=5, minMana=20, combatMana=15, selfTarget=false, inCombat=true },
        { names={"神圣之灵","Divine Spirit"}, tex={"Spell_Holy_DivineSpirit"}, lead=45, minMana=25, selfTarget=true, inCombat=false },
    },
    MAGE = {
        { names={"奥术智慧","Arcane Intellect"}, tex={"Spell_Holy_MagicalSentry"}, lead=45, minMana=25, selfTarget=true, inCombat=false },
        { names={"冰甲术","Ice Armor","霜甲术","Frost Armor","魔甲术","Mage Armor"}, tex={"Spell_Frost_FrostArmor02","Spell_MageArmor"}, lead=45, minMana=25, selfTarget=false, inCombat=false },
    },
    DRUID = {
        { names={"野性印记","Mark of the Wild"}, tex={"Spell_Nature_Regeneration"}, lead=45, minMana=25, selfTarget=true, inCombat=false },
        { names={"荆棘术","Thorns"}, tex={"Spell_Nature_Thorns"}, lead=25, minMana=25, selfTarget=true, inCombat=false },
        { names={"清晰预兆","Omen of Clarity"}, tex={"Spell_Nature_CrystalBall"}, lead=25, minMana=25, selfTarget=false, inCombat=false },
    },
    WARLOCK = {
        { names={"魔甲术","Demon Armor","恶魔皮肤","Demon Skin"}, tex={"Spell_Shadow_RagingScream"}, lead=45, minMana=25, selfTarget=false, inCombat=false },
    },
    SHAMAN = {
        { names={"闪电之盾","Lightning Shield"}, tex={"Spell_Nature_LightningShield"}, lead=25, combatLead=5, minMana=25, combatMana=20, selfTarget=false, inCombat=true },
        { names={"风怒武器","Windfury Weapon","火舌武器","Flametongue Weapon","石化武器","Rockbiter Weapon"}, isImbue=true, lead=25, minMana=20, selfTarget=false, inCombat=false },
    },
    HUNTER = {
        { names={"雄鹰守护","Aspect of the Hawk","灵猴守护","Aspect of the Monkey"}, tex={"Spell_Nature_RavenForm","Ability_Hunter_AspectOfTheMonkey"}, lead=0, minMana=10, selfTarget=false, inCombat=false },
        { names={"强击光环","Trueshot Aura"}, tex={"Ability_TrueShot"}, lead=45, minMana=20, selfTarget=false, inCombat=false },
    },
    WARRIOR = {
        { names={"战斗怒吼","Battle Shout"}, tex={"Ability_Warrior_BattleShout"}, lead=10, combatLead=8, minMana=0, minRage=10, selfTarget=false, inCombat=true },
    },
}
VF.buffRemaining = function(names, texHints)
    local now = GetTime()
    for i=1,32 do
        local a, b, c, d, dur, exp = UnitBuff("player", i)
        if not a then return nil end
        local sa, sb = tostring(a), tostring(b or "")
        local matched = false
        if names then
            for _, nm in ipairs(names) do
                if sa == nm or string.find(sa, nm, 1, true) then
                    matched = true
                    break
                end
            end
        end
        if not matched and texHints then
            for _, th in ipairs(texHints) do
                if string.find(sa, th, 1, true) or string.find(sb, th, 1, true) then
                    matched = true
                    break
                end
            end
        end
        if matched then
            if VF.isModern and type(exp) == "number" and exp > 0 then
                return math.max(0, exp - now)
            end
            return 9999
        end
    end
    return nil
end
VF.spellReadyForBuff = function(nm)
    if VF.isModern and IsUsableSpell then
        local usable, noMana = IsUsableSpell(nm)
        if not usable or noMana then return false end
    end
    if GetSpellCooldown then
        local ok, start, dur = pcall(GetSpellCooldown, nm)
        if ok and start and dur and start > 0 and dur > 1.5 and (start + dur) > (GetTime() + 0.25) then
            return false
        end
    end
    return true
end
VF.scanMissingBuff = function(inCombat)
    if UnitIsDeadOrGhost("player") then return nil, false end
    if not VF.findSpellNames then return nil, false end
    if not inCombat and VF.buffRemaining({"进食","吃喝","饮水","喝水","Food","Drink"}, {"INV_Misc_Fork","Drink"}) then
        return nil, false
    end
    if not UnitClass then return nil, false end
    local _, engClass = UnitClass("player")
    local groups = engClass and VF.classBuffGroups[engClass] or nil
    if not groups then return nil, false end
    local nowT = GetTime()
    if not VF.knownSpellsCache or (nowT - (VF.knownSpellsAt or 0)) >= 2.0 then
        VF.knownSpellsCache = VF.findSpellNames()
        VF.knownSpellsAt = nowT
    end
    local known = VF.knownSpellsCache
    local ptype = UnitPowerType("player")
    local pcur = VF.unitPower("player")
    local pmax = math.max(1, VF.unitPowerMax("player"))
    local manaPct = (ptype == 0) and (100 * pcur / pmax) or 100
    local rage = (ptype == 1) and pcur or 0
    for _, grp in ipairs(groups) do
        if (not inCombat) or grp.inCombat then
            local pick = nil
            for _, nm in ipairs(grp.names) do
                if known[nm] then pick = nm; break end
            end
            if pick then
                local need = false
                if grp.isImbue then
                    if GetWeaponEnchantInfo then
                        local hasMH, mhExp = GetWeaponEnchantInfo()
                        local rem = (hasMH and type(mhExp) == "number") and (mhExp / 1000.0) or nil
                        if not rem or rem <= (grp.lead or 25) then need = true end
                    end
                elseif grp.isAura then
                    local form = GetShapeshiftForm and GetShapeshiftForm() or 0
                    if form == 0 and VF.buffRemaining(grp.names, grp.tex) == nil then
                        need = true
                    end
                else
                    local rem = VF.buffRemaining(grp.names, grp.tex)
                    local lead = inCombat and (grp.combatLead or grp.lead or 4) or (grp.lead or 25)
                    if rem == nil or rem <= lead then need = true end
                end
                if need then
                    local reqMana = inCombat and (grp.combatMana or grp.minMana or 15) or (grp.minMana or 20)
                    local reqRage = grp.minRage or 0
                    local powerOk = (reqRage > 0 and rage >= reqRage) or (reqRage == 0 and (reqMana == 0 or manaPct >= reqMana))
                    if powerOk and VF.spellReadyForBuff(pick) then
                        return pick, grp.selfTarget and true or false
                    end
                end
            end
        end
    end
    return nil, false
end
VF.defaultCombatBuff = function()
    if not UnitClass then return nil, false end
    local _, engClass = UnitClass("player")
    local groups = engClass and VF.classBuffGroups[engClass] or nil
    if not groups then return nil, false end
    local known = VF.findSpellNames()
    for _, grp in ipairs(groups) do
        if grp.inCombat then
            for _, nm in ipairs(grp.names) do
                if known[nm] then return nm, grp.selfTarget and true or false end
            end
        end
    end
    return nil, false
end
VF.buffMacroText = function(spell, selfTarget)
    if not spell or spell == "" then return "" end
    if selfTarget then return "/cast [@player] " .. spell end
    return "/cast " .. spell
end
VF.castNeededBuff = function(inCombat)
    local spell, selfT = VF.scanMissingBuff(inCombat)
    if spell and CastSpellByName then
        CastSpellByName(spell, selfT and 1 or nil)
        return true
    end
    return false
end
VF.buffAliases = {
    BattleShout = {"BattleShout", "Battle Shout", "战斗怒吼"},
    INV_Misc_Fork = {"INV_Misc_Fork", "Food", "进食", "吃喝", "Well Fed"},
    Drink = {"Drink", "饮水", "喝水"},
    Ability_Gouge = {"Ability_Gouge", "Rend", "撕裂"},
}
f:SetWidth(VF.v3Cols * VF.v3Size)
f:SetHeight(VF.v3Size * 2 + VF.v3Gap)
f:SetPoint("TOP",UIParent,"TOP",132,VF.topOffsetY())
f:SetFrameStrata("TOOLTIP")
for i=1,31 do
    local t = f:CreateTexture(nil,"OVERLAY")
    t:SetWidth(size)
    t:SetHeight(size)
    t:SetPoint("TOPLEFT",f,"TOPLEFT",(i-1)*size,0)
    VF.cells[i] = t
end
VF.setColor(VF.cells[1],1,0,1)
VF.setColor(VF.cells[31],0,1,1)
for i=1,29 do VF.r0bits[i] = 0 end

-- VisorField v3 compact RGB ribbon textures (2 rows x 69 cells, 5px each, 3px dark gap = 13px tall)
VF.v3Bg = f:CreateTexture(nil,"BACKGROUND")
if VF.v3Bg then
    VF.v3Bg:SetAllPoints(f)
    VF.setColor(VF.v3Bg,0.02,0.02,0.03,0.92)
end
for i=1,VF.v3Cols do
    local ta = f:CreateTexture(nil,"OVERLAY")
    ta:SetWidth(VF.v3Size)
    ta:SetHeight(VF.v3Size)
    ta:SetPoint("TOPLEFT",f,"TOPLEFT",(i-1)*VF.v3Size,0)
    VF.v3RowA[i] = ta
    local tb = f:CreateTexture(nil,"OVERLAY")
    tb:SetWidth(VF.v3Size)
    tb:SetHeight(VF.v3Size)
    tb:SetPoint("TOPLEFT",f,"TOPLEFT",(i-1)*VF.v3Size,-(VF.v3Size+VF.v3Gap))
    VF.v3RowB[i] = tb
end
VF.setColor(VF.v3RowA[1],1,0,1)
VF.setColor(VF.v3RowA[2],1,1,0)
VF.setColor(VF.v3RowA[VF.v3Cols-1],0,0,0)
VF.setColor(VF.v3RowA[VF.v3Cols],0,1,1)
VF.setColor(VF.v3RowB[1],1,0,1)
VF.setColor(VF.v3RowB[2],0,1,0)
VF.setColor(VF.v3RowB[VF.v3Cols-1],0,0,0)
VF.setColor(VF.v3RowB[VF.v3Cols],0,1,1)

-- Sleek mouse-transparent mini Chinese status bar directly underneath the slim top-center ribbon
VF.hud = CreateFrame("Frame","VisorFieldMiniHUD",UIParent)
VF.hud:SetWidth(VF.v3Cols * VF.v3Size)
VF.hud:SetHeight(17)
VF.hud:SetPoint("TOP",f,"BOTTOM",0,-2)
VF.hud:SetFrameStrata("HIGH")
if VF.hud.EnableMouse then VF.hud:EnableMouse(false) end
VF.hudBg = VF.hud:CreateTexture(nil,"BACKGROUND")
if VF.hudBg then
    VF.hudBg:SetAllPoints(VF.hud)
    VF.setColor(VF.hudBg,0.05,0.07,0.11,0.72)
end
VF.hudDot = VF.hud:CreateTexture(nil,"OVERLAY")
if VF.hudDot then
    VF.hudDot:SetWidth(4)
    VF.hudDot:SetHeight(11)
    VF.hudDot:SetPoint("LEFT",VF.hud,"LEFT",4,0)
    VF.setColor(VF.hudDot,0.25,0.90,0.45,0.95)
end
if VF.hud.CreateFontString then
    VF.hudText = VF.hud:CreateFontString(nil,"OVERLAY","GameFontNormalSmall")
    if VF.hudText then
        VF.hudText:SetPoint("LEFT",VF.hud,"LEFT",12,0)
        VF.hudText:SetTextColor(0.88,0.94,1.0,1.0)
        VF.hudText:SetText("VF 精简模式已就绪 (/vf hud 开关状态条)")
    end
end

local function shown(frame)
    return frame and frame:IsVisible()
end

local function healthy(unit)
    return UnitHealth(unit) / math.max(1,UnitHealthMax(unit))
end

local function hasBuff(substr)
    local pats = VF.buffAliases[substr]
    for i=1,32 do
        local a, b = UnitBuff("player",i)
        if not a then return false end
        local sa, sb = tostring(a), tostring(b or "")
        if string.find(sa,substr,1,true) or string.find(sb,substr,1,true) then return true end
        if pats then
            for _, p in ipairs(pats) do
                if string.find(sa,p,1,true) or string.find(sb,p,1,true) then return true end
            end
        end
    end
    return false
end

local function hasTargetDebuff(substr)
    if not UnitExists("target") then return false end
    local pats = VF.buffAliases[substr]
    for i=1,32 do
        local a, b = UnitDebuff("target",i)
        if not a then return false end
        local sa, sb = tostring(a), tostring(b or "")
        if string.find(sa,substr,1,true) or string.find(sb,substr,1,true) then return true end
        if pats then
            for _, p in ipairs(pats) do
                if string.find(sa,p,1,true) or string.find(sb,p,1,true) then return true end
            end
        end
    end
    return false
end

local function findLearnedSpell(names)
    local best, bestSlot
    local now = GetTime()
    for i=1,GetNumSpellTabs() do
        local _,_,offset,count=GetSpellTabInfo(i)
        for slot=offset+1,offset+count do
            local name,rank=VF.spellName(slot)
            if name and names[name] then
                local start,duration,enabled=GetSpellCooldown(slot,BOOKTYPE_SPELL)
                if enabled~=0 and start and (start==0 or start+duration<=now) then
                    best=name
                    if rank and rank~="" then best=name.."("..rank..")" end
                    bestSlot=slot
                end
            end
        end
    end
    return best, bestSlot
end

local function castLearned(names, onSelf)
    local spell = findLearnedSpell(names)
    if not spell then return false end
    if onSelf then CastSpellByName(spell, 1) else CastSpellByName(spell) end
    return true
end

local _interruptSpells = {
    ["Shield Bash"]=1, ["盾击"]=1, ["Pummel"]=1, ["拳击"]=1,
    ["Kick"]=1, ["脚踢"]=1, ["Counterspell"]=1, ["法术反制"]=1, ["Earth Shock"]=1, ["地震术"]=1,
}
local _emergencySpells = {
    ["Divine Shield"]=1, ["圣盾术"]=1, ["Lay on Hands"]=1, ["圣疗术"]=1,
    ["Ice Block"]=1, ["寒冰屏障"]=1, ["Feign Death"]=1, ["假死"]=1,
    ["Vanish"]=1, ["消失"]=1, ["Evasion"]=1, ["闪避"]=1,
    ["Shield Wall"]=1, ["盾墙"]=1, ["Power Word: Shield"]=1, ["真言术：盾"]=1,
}
local _chargeSpells = {["Charge"]=1, ["冲锋"]=1}
local _battleShoutSpells = {["Battle Shout"]=1, ["战斗怒吼"]=1}
local _executeSpells = {["Execute"]=1, ["斩杀"]=1}
local _rendSpells = {["Rend"]=1, ["撕裂"]=1}
local _victorySpells = {["Victory Rush"]=1, ["乘胜追击"]=1, ["Overpower"]=1, ["压制"]=1}
local _heroicSpells = {["Heroic Strike"]=1, ["英勇打击"]=1}

local function targetIsCasting()
    if UnitCastingInfo then
        local name, _, _, _, _, _, _, notInterruptible = UnitCastingInfo("target")
        if name and not notInterruptible then return true end
    end
    if UnitChannelInfo then
        local name, _, _, _, _, _, notInterruptible = UnitChannelInfo("target")
        if name and not notInterruptible then return true end
    end
    return GetTime() < VF.targetCastUntil
end

local function suitable(unit)
    if not UnitExists(unit) or UnitIsPlayer(unit) or UnitPlayerControlled(unit)
       or not UnitCanAttack("player",unit) or UnitIsDead(unit) then return false end
    local ctype = UnitCreatureType and UnitCreatureType(unit) or nil
    if ctype == "Critter" or ctype == "小动物" then return false end
    local level = UnitLevel(unit)
    return level > 0 and level <= UnitLevel("player")+2 and UnitClassification(unit)=="normal"
       and not VF.isTappedOther(unit)
end

-- Is this unit a mob at all (regardless of whether it is worth fighting)?
--
-- This used to be `suitable()`, which ALSO requires `level <= player+2` and a "normal"
-- classification. That conflated two different questions and broke quest-mob detection: the
-- moment a kill objective pointed at a mob 3 levels above us (utterly normal in the starter
-- chains) `questTarget()` answered false, so tgt_q was false for the whole run and every red
-- bar looked identical to the bot. "Is it a quest mob" and "should I fight it" are separate.
local function identifiable(unit)
    if not UnitExists(unit) or UnitIsPlayer(unit) or UnitPlayerControlled(unit)
       or not UnitCanAttack("player",unit) or UnitIsDead(unit) then return false end
    local ctype = UnitCreatureType and UnitCreatureType(unit) or nil
    if ctype == "Critter" or ctype == "小动物" then return false end
    -- A mob someone else already tapped gives us no kill credit, so it is not OUR objective.
    return not VF.isTappedOther(unit)
end

-- Strip case, whitespace, full-width colons and the trailing "3/10" progress counter, so that
-- "杀死 10 只 夜行蜘蛛：3/10" and "杀死10只夜行蜘蛛" normalise to the same string.
local function normLabel(s)
    s = string.lower(s or "")
    s = string.gsub(s, "%s+", "")
    s = string.gsub(s, "：", ":")
    s = string.gsub(s, ":?%d+/%d+$", "")
    -- Colour codes and quest-tracker decorations never carry meaning here.
    s = string.gsub(s, "|c%x%x%x%x%x%x%x%x", "")
    s = string.gsub(s, "|r", "")
    return s
end

local function killMatches(text,name)
    local label = normLabel(text)
    local n = normLabel(name)
    if n == "" or label == "" then return false end
    if label == n then return true end
    -- Quest text is "<verb> <count> <name>" in every locale, so the mob name usually sits at the
    -- END of the string. Requiring equality (the old code) only ever matched the English
    -- "Kill X" form and the three bare Chinese prefixes; any locale that puts a count or a
    -- measure word in front ("杀死 10 只 X", "Kill 12 X") silently matched nothing.
    -- Lua 5.0 (WoW 1.12) has no `#` length operator: use string.len().
    if string.sub(label, -string.len(n)) == n then return true end
    if label == "kill"..n or label == n.."slain" then return true end
    -- Containment, both ways. Objective text is not a fixed template: it can be
    -- "杀死 10 只 断骨骷髅", "断骨骷髅：3/10", "Slay 8 Rattlecage Skeletons" or a tracker line with a
    -- count wedged in the middle. Any of those contains the unit name, so asking "does the text
    -- contain the name" answers every locale without a table of verbs or measure words -- which
    -- is the point: the bot must recognise the mob from the quest log, not from a list of quests
    -- somebody typed in advance.
    if string.len(n) >= 2 and string.find(label, n, 1, true) then return true end
    -- ...and the reverse: an objective may name the family ("骷髅") while the unit is a specific
    -- member ("断骨骷髅"). Only for names long enough that a match cannot be a coincidence.
    if string.len(label) >= 2 and string.len(n) >= 2 and string.find(n, label, 1, true) then
        return true
    end
    return false
end

-- Name -> {t=last check, v=isQuestMob}. Scanning the quest log for every unit every frame is
-- wasteful now that the check no longer short-circuits on a level test, and a mob's quest status
-- cannot change within half a second.
local questCache = {}
local trackedIndex, trackedTitle
local marlaActive, hasRemains, spiderStage = false, false, nil

local function carryingRemains()
    for bag=0,4 do
        for slot=1,VF.bagSlots(bag) do
            local link = VF.bagLink(bag,slot)
            if link and string.find(link, "item:16333:", 1, true) then return true end
        end
    end
    return false
end

local function questTarget(unit)
    local name = UnitName(unit)
    if not name then return false end
    if not identifiable(unit) then return false end
    local now = GetTime()
    if marlaActive then
        return not hasRemains and (name=="塞缪尔·菲普斯" or name=="Samuel Fipps")
    end
    if spiderStage then
        if spiderStage=="young" then return name=="小夜行蜘蛛" or name=="Young Night Web Spider" end
        return name=="夜行蜘蛛" or name=="Night Web Spider"
    end
    local hit = questCache[name]
    if hit and now - hit.t < 0.5 then return hit.v end
    if trackedTitle and VF.learnedDrops and VF.learnedDrops[name] == trackedTitle then
        questCache[name] = {t=now, v=true}
        return true
    end
    if VF.isModern and UnitGUID then
        local npcId = VF.npcIdFromGUID(UnitGUID(unit))
        if npcId then
            if VF.cqNpcIds and VF.cqNpcIds[npcId] then
                questCache[name] = {t=now, v=true}
                return true
            end
            if QuestieLoader and QuestieLoader.ImportModule then
                local okQ, qTips = pcall(QuestieLoader.ImportModule, QuestieLoader, "QuestieTooltips")
                if okQ and type(qTips) == "table" and type(qTips.lookupByKey) == "table" then
                    local entries = qTips.lookupByKey["m_" .. tostring(npcId)]
                    if type(entries) == "table" then
                        for _, tip in pairs(entries) do
                            local obj = type(tip) == "table" and tip.objective or nil
                            if type(obj) == "table" and not obj.Completed then
                                questCache[name] = {t=now, v=true}
                                return true
                            end
                        end
                    end
                end
            end
        end
    end
    local drops = VisorFieldDrops and VisorFieldDrops[name] or nil
    local found = false
    for q=1,GetNumQuestLogEntries() do
        if found then break end
        local questName,_,_,header,_,complete = GetQuestLogTitle(q)
        if not header and complete~=1 and (not trackedTitle or trackedTitle==questName) then
            for j=1,GetNumQuestLeaderBoards(q) do
                if found then break end
                local text,kind,done = GetQuestLogLeaderBoard(j,q)
                if text and not done then
                    if kind=="monster" and killMatches(text,name) then
                        found = true
                    elseif kind=="item" and drops then
                        for _,item in ipairs(drops) do
                            if killMatches(text,item) then found = true end
                        end
                    end
                end
            end
        end
    end
    questCache[name] = {t=now, v=found}
    return found
end

local function normalizeTitle(s)
    if not s then return "" end
    -- Strip WoW color codes and quest-level addon prefixes like "[1] ", "[2+] "
    s = string.gsub(s, "|c%x%x%x%x%x%x%x%x", "")
    s = string.gsub(s, "|r", "")
    s = string.gsub(s, "^%s*%[%d+[%+%-%*]?%]%s*", "")
    s = string.gsub(s, "^%s+", "")
    s = string.gsub(s, "%s+$", "")
    return s
end

-- Compact IDs sent to the controller. Match full quest titles after stripping addon prefixes.
local turninTitles = {
    ["玛拉的遗愿"]=9, ["Marla's Last Wish"]=9,
    ["The Damned"]=8, ["被诅咒者"]=8,
    ["Rude Awakening"]=1, ["突然醒来"]=1,
    ["The Mindless Ones"]=2, ["无脑的僵尸"]=2,
    ["Rattling the Rattlecages"]=3, ["断骨骷髅"]=3,
    ["Scavenging Deathknell"]=4, ["捡破烂"]=4,
    ["Night Web's Hollow"]=5, ["夜行蜘蛛洞穴"]=5,
    ["The Scarlet Crusade"]=6, ["血色十字军"]=6,
    ["The Red Messenger"]=7, ["十字军信使"]=7, ["红色信使"]=7, ["红衣信使"]=7, ["血色信使"]=7,
}
local repairNames = {
    ["Blacksmith Rand"]=true, ["铁匠兰德"]=true, ["铁匠兰德尔"]=true,
    ["Harold Raims"]=true, ["哈洛德·莱姆斯"]=true,
    ["Archibald Kava"]=true, ["阿基班德·卡瓦"]=true,
}
local function receiverCode(unit)
    local name = UnitName(unit) or ""
    if repairNames[name] then return 5 end
    if string.find(name,"Elreth",1,true) or string.find(name,"艾尔雷斯",1,true) then return 4 end
    if string.find(name,"Sarvis",1,true) or string.find(name,"萨维斯",1,true) then return 1 end
    if string.find(name,"Saltain",1,true) or string.find(name,"萨尔坦",1,true) then return 2 end
    if string.find(name,"Arren",1,true) or string.find(name,"阿伦",1,true) then return 3 end
    return 0
end
VF.rewardSeq, VF.rewardCode, VF.rewardNpc, VF.combatCredits = 0,0,0,0
VF.lastObjectiveRem = -1
local function readTurnin(now)
    local nextCode, stillListed = 0,false
    for i=1,GetNumQuestLogEntries() do
        local name,_,_,header,_,complete=GetQuestLogTitle(i)
        if name and not header then
            local title=normalizeTitle(name)
            if VF.rewardTitle == title then stillListed=true end
            if complete==1 and nextCode==0 then nextCode=turninTitles[title] or 0 end
        end
    end
    if VF.rewardTitle then
        if now <= VF.rewardDeadline and not stillListed then
            VF.rewardSeq=VF.mod(VF.rewardSeq+1,256)
            VF.rewardCode=turninTitles[VF.rewardTitle] or 0
            VF.rewardNpc=VF.pendingRewardNpc
            VF.rewardTitle=nil
        elseif now > VF.rewardDeadline then VF.rewardTitle=nil end
    end
    return nextCode
end

local function finished(title)
    local want = normalizeTitle(title)
    if want == "" then return false end
    for i=1,GetNumQuestLogEntries() do
        local name,_,_,header,_,complete = GetQuestLogTitle(i)
        if not header and normalizeTitle(name)==want and complete==1 then return true end
    end
    return false
end

local function anyQuestComplete()
    for i=1,GetNumQuestLogEntries() do
        local _,_,_,header,_,complete = GetQuestLogTitle(i)
        if not header and complete==1 then return true end
    end
    return false
end

local function useSlot(slot)
    if not HasAction(slot) or GetActionText(slot) then return false end
    local usable = IsUsableAction(slot)
    local start,duration,enabled = GetActionCooldown(slot)
    local rng = IsActionInRange(slot)
    return usable and enabled~=0 and enabled~=false and (start==0 or start+duration<=GetTime())
       and rng~=0 and rng~=false
end

local function slot3Needed()
    if not useSlot(3) then return false end
    local tex = GetActionTexture(3) or ""
    if string.find(tostring(tex),"BattleShout",1,true) and hasBuff("BattleShout") then
        return false
    end
    return true
end

local function inMelee()
    local tier, known5 = VF.targetRangeTier()
    if tier >= 3 then return true end
    if tier == 2 and not known5 then return true end
    return false
end

local function lootAll()
    if shown(StaticPopup1) and StaticPopup1.which == "LOOT_BIND" and StaticPopup1Button1 and StaticPopup1Button1.Click then
        StaticPopup1Button1:Click()
    end
    local n = GetNumLootItems and GetNumLootItems() or 0
    if n <= 0 then return end
    for i=1,n do
        if LootSlot then LootSlot(i) end
        if ConfirmLootSlot then ConfirmLootSlot(i) end
    end
    if not (IsShiftKeyDown and IsShiftKeyDown()) then
        for i=1,4 do
            local b = VF.glob("LootButton"..i)
            if shown(b) and b.Click then b:Click() end
        end
    end
    if CloseLoot and (GetNumLootItems() or 0)==0 then
        CloseLoot()
    end
end

local function routedTitle(title)
    local t = normalizeTitle(title)
    return t=="The Mindless Ones" or t=="无脑的僵尸"
        or t=="Rattling the Rattlecages" or t=="断骨骷髅"
        or t=="Rude Awakening" or t=="突然醒来"
end

local function bestQuestReward()
    local choices = GetNumQuestChoices()
    if not choices or choices <= 0 then return 0 end
    if choices == 1 then return 1 end
    local _, engClass = UnitClass("player")
    local wantArmor = {
        WARRIOR="Mail", PALADIN="Mail", HUNTER="Leather", SHAMAN="Leather",
        ROGUE="Leather", DRUID="Leather", MAGE="Cloth", PRIEST="Cloth", WARLOCK="Cloth",
    }
    local pref = wantArmor[engClass or ""] or ""
    local bestIdx, bestScore = 1, -1
    for i=1,choices do
        local link = GetQuestItemLink and GetQuestItemLink("choice", i) or nil
        local score = 0
        if link then
            local _, _, rarity, minLvl, itype, subtype, _, equipLoc = GetItemInfo(link)
            score = (rarity or 1) * 100 + (minLvl or 0) * 5
            if equipLoc and equipLoc ~= "" then score = score + 40 end
            if subtype == pref then score = score + 60 end
            if engClass == "WARRIOR" and (itype == "Weapon" or subtype == "Shields" or subtype == "Leather" or subtype == "Mail") then
                score = score + 50
            end
        end
        if score > bestScore then
            bestScore = score
            bestIdx = i
        end
    end
    return bestIdx
end

-- Mode 2 is shared by several pages. Only the reward page can issue a receipt.
VF.turninNpc = {1,1,1,2,3,3,3,4,4}
function VF.dialogStage()
    if shown(QuestFrameDetailPanel) then return 2 end
    if shown(QuestFrameProgressPanel) then return 3 end
    if shown(QuestFrameRewardPanel) then return 4 end
    return 1
end

function VF.sameDialog()
    local page=VF.dialogStage()
    if page~=VF.lastPage or receiverCode("npc")~=VF.lastSpeaker then return false end
    if page==1 then return true end
    local title=normalizeTitle(GetTitleText())
    if title~=VF.lastTitle then return false end
    if page>=3 then
        local code=turninTitles[title]
        if VF.turnin and VF.turnin>0 and code~=VF.turnin then return false end
        if code and VF.lastSpeaker~=0 and VF.turninNpc[code]~=VF.lastSpeaker then return false end
        if code and not finished(title) then return false end
    end
    return true
end

-- Find the visible default quest button, including a completed gossip title.
local function dialog()
    if shown(QuestFrameDetailPanel) then return AcceptQuest end
    if shown(QuestFrameProgressPanel) and IsQuestCompletable() then return CompleteQuest end
    if shown(QuestFrameRewardPanel) then
        local idx = bestQuestReward()
        return function()
            local title=normalizeTitle(GetTitleText())
            if finished(title) then
                VF.rewardTitle=title
                VF.rewardDeadline=GetTime()+10
                VF.pendingRewardNpc=receiverCode("npc")
            end
            GetQuestReward(idx)
        end
    end
    if shown(QuestFrameGreetingPanel) then
        for i=1,GetNumActiveQuests() do
            if finished(GetActiveTitle(i)) then return function() SelectActiveQuest(i) end end
        end
        for i=1,GetNumAvailableQuests() do
            if routedTitle(GetAvailableTitle(i)) then return function() SelectAvailableQuest(i) end end
        end
        if GetNumAvailableQuests()>0 then return function() SelectAvailableQuest(1) end end
    end
    if shown(GossipFrame) then
        -- Classic Era 1.14 C_GossipInfo API (works even under CinderDialogue skin!)
        if C_GossipInfo then
            if C_GossipInfo.GetActiveQuests then
                local act = C_GossipInfo.GetActiveQuests()
                if act then
                    for idx, q in ipairs(act) do
                        local qTitle = q and (q.title or q.name) or ""
                        if (q and q.isComplete) or finished(qTitle) then
                            local qid = (q and q.questID) or idx
                            return function()
                                if C_GossipInfo.SelectActiveQuest then C_GossipInfo.SelectActiveQuest(qid) end
                            end
                        end
                    end
                end
            end
            if C_GossipInfo.GetAvailableQuests then
                local avail = C_GossipInfo.GetAvailableQuests()
                if avail and VF.tlen(avail) > 0 then
                    local pick = avail[1]
                    for _, q in ipairs(avail) do
                        if q and routedTitle(q.title or q.name) then pick = q; break end
                    end
                    local qid = (pick and pick.questID) or 1
                    return function()
                        if C_GossipInfo.SelectAvailableQuest then C_GossipInfo.SelectAvailableQuest(qid) end
                    end
                end
            end
            if C_GossipInfo.GetOptions then
                local opts = C_GossipInfo.GetOptions()
                if opts and VF.tlen(opts) > 0 then
                    if receiverCode("npc")==5 then
                        for idx, opt in ipairs(opts) do
                            if opt and (opt.type=="vendor" or opt.icon==132060) then
                                local oid = opt.gossipOptionID or idx
                                return function() C_GossipInfo.SelectOption(oid) end
                            end
                        end
                    end
                    if UnitIsGhost("player") then
                        local oid = opts[1].gossipOptionID or 1
                        return function() C_GossipInfo.SelectOption(oid) end
                    end
                end
            end
        end
        if VF.isModern and GetGossipActiveQuests and SelectGossipActiveQuest then
            -- 1.14.2 Classic Era uses stride-6 GetGossipActiveQuests even when CinderDialogue shrouds GossipFrame
            local act = {GetGossipActiveQuests()}
            local nAct = VF.tlen(act)
            if nAct >= 6 then
                for i=1,nAct,6 do
                    local qTitle, qComplete = act[i], act[i+3]
                    if qComplete or finished(qTitle) then
                        local idx = (i - 1) / 6 + 1
                        return function() SelectGossipActiveQuest(idx) end
                    end
                end
            end
        end
        if VF.isModern and GetGossipAvailableQuests and SelectGossipAvailableQuest then
            -- 1.14.2 Classic Era uses stride-7 GetGossipAvailableQuests
            local avail = {GetGossipAvailableQuests()}
            local nAvail = VF.tlen(avail)
            if nAvail >= 7 then
                local pickIdx = 1
                for i=1,nAvail,7 do
                    if routedTitle(avail[i]) then
                        pickIdx = (i - 1) / 7 + 1
                        break
                    end
                end
                return function() SelectGossipAvailableQuest(pickIdx) end
            end
        end
        if receiverCode("npc")==5 and GetGossipOptions and SelectGossipOption then
            local options={GetGossipOptions()}
            for i=2,VF.tlen(options),2 do
                if options[i]=="vendor" then
                    local choice=i/2
                    return function() SelectGossipOption(choice) end
                end
            end
        end
        if UnitIsGhost("player") and SelectGossipOption then
            return function() SelectGossipOption(1) end
        end
        local available
        for i=1,32 do
            local b=VF.glob("GossipTitleButton"..i)
            if shown(b) and b.type=="Available" and (not available or routedTitle(b:GetText())) then available=b end
            if shown(b) and b.type=="Active" then
                local iconObj=VF.glob("GossipTitleButton"..i.."GossipIcon")
                local iconTex=iconObj and iconObj:GetTexture() or ""
                if finished(b:GetText()) or string.find(tostring(iconTex),"ActiveQuestIcon",1,true) then
                    return function() b:Click() end
                end
            end
        end
        if available then return function() available:Click() end end
    end
end

local function blocked()
    return GetTime()<VF.castingUntil or UnitOnTaxi("player") or shown(TradeFrame) or
        not UnitExists("player") or UnitIsDeadOrGhost("player") or
        VF.chatOpen() or shown(GameMenuFrame) or shown(WorldMapFrame) or
        (shown(StaticPopup1) and StaticPopup1.which~="LOOT_BIND") or shown(MerchantFrame) or shown(QuestLogFrame) or shown(MovieFrame)
end

local function closeDialogue()
    if shown(GossipFrame) then
        if C_GossipInfo and C_GossipInfo.CloseGossip then C_GossipInfo.CloseGossip()
        elseif CloseGossip then CloseGossip() end
    elseif DeclineQuest then
        DeclineQuest()
    end
end

local function objectNeeded()
    if UnitExists("mouseover") or not shown(GameTooltip) or GetMouseFocus()~=WorldFrame then return false end
    local name=GameTooltipTextLeft1:GetText()
    if not name or name=="" then return false end
    if marlaActive then
        return hasRemains and (name=="玛拉的坟墓" or name=="玛拉之墓" or name=="Marla's Grave")
    end
    if trackedTitle and turninTitles[normalizeTitle(trackedTitle)]==4 and
       (name=="Equipment Boxes" or name=="Equipment Box" or name=="物资箱" or name=="装备箱" or name=="装备箱子") then
        return true
    end
    for q=1,GetNumQuestLogEntries() do
        for j=1,GetNumQuestLeaderBoards(q) do
            local text,kind,done=GetQuestLogLeaderBoard(j,q)
            if trackedIndex and q~=trackedIndex then done=true end
            if not done and text and (kind=="object" or kind=="item")
               and string.find(text,name,1,true) then return true end
        end
    end
    return false
end

-- Only offer an actual learned direct heal. This works independently of action-bar
-- layout; damage-only classes retain their existing potion and recovery actions.
local directHeal = {["Lesser Heal"]=1, ["次级治疗术"]=1, ["Flash Heal"]=1, ["快速治疗"]=1,
    ["Healing Touch"]=1, ["治疗之触"]=1, ["Healing Wave"]=1, ["治疗波"]=1,
    ["Holy Light"]=1, ["圣光术"]=1}
local healRetryAt=0
local function availableHeal()
    if GetTime()<healRetryAt or UnitPowerType("player")~=0 or VF.unitPower("player")<=0 then return end
    local best
    for i=1,GetNumSpellTabs() do
        local _,_,offset,count=GetSpellTabInfo(i)
        for slot=offset+1,offset+count do
            local name,rank=VF.spellName(slot)
            if name and directHeal[name] then
                local start,duration,enabled=GetSpellCooldown(slot,BOOKTYPE_SPELL)
                if enabled~=0 and start and (start==0 or start+duration<=GetTime()) then
                    best=name
                    if rank and rank~="" then best=name.."("..rank..")" end
                end
            end
        end
    end
    return best
end

local function partyHealTarget()
    local lowest,recipient=0.60,nil
    for i=1,VF.numParty() do
        local unit="party"..i
        if UnitIsConnected(unit) and not UnitIsDeadOrGhost(unit) and CheckInteractDistance(unit,4) then
            local hp=healthy(unit)
            if hp<lowest then lowest,recipient=hp,unit end
        end
    end
    return recipient
end

local function healParty()
    local unit=partyHealTarget()
    local spell=unit and availableHeal()
    if not spell or blocked() then return end
    local restore=UnitExists("target") and not UnitIsUnit("target",unit)
    local empty=not UnitExists("target")
    TargetUnit(unit)
    if UnitIsUnit("target",unit) then
        healRetryAt=GetTime()+4
        CastSpellByName(spell)
    end
    if restore then TargetLastTarget() elseif empty then ClearTarget() end
end

local function findBagFood()
    if hasBuff("INV_Misc_Fork") or hasBuff("Drink") then return nil, nil end
    for bag=0,4 do
        local slots = VF.bagSlots(bag)
        for slot=1,slots do
            local tex = VF.bagInfo(bag, slot)
            local link = VF.bagLink(bag, slot) or ""
            if (tex and string.find(tostring(tex), "INV_Misc_Food_", 1, true))
               or string.find(link, "面包", 1, true) or string.find(link, "肉", 1, true)
               or string.find(link, "Bread", 1, true) or string.find(link, "Jerky", 1, true) then
                return bag, slot
            end
        end
    end
    return nil, nil
end

local function findBagPotion()
    for bag=0,4 do
        local slots = VF.bagSlots(bag)
        for slot=1,slots do
            local link = VF.bagLink(bag, slot) or ""
            if string.find(link, "Healing Potion", 1, true) or string.find(link, "治疗药水", 1, true) then
                local start, dur, en = VF.bagCooldown(bag, slot)
                if en ~= 0 and (start == 0 or start + dur <= GetTime()) then
                    return bag, slot
                end
            end
        end
    end
    return nil, nil
end

local function context()
    if blocked() then return end
    if shown(LootFrame) and GetNumLootItems()>0 then
        return lootAll, 1
    end
    local action=dialog()
    if action then return action, 2 end
    if shown(QuestFrame) or shown(GossipFrame) then return closeDialogue, 3 end
    local fight=UnitAffectingCombat("player")
    if fight and healthy("player")<0.30 then
        if useSlot(7) then return function() UseAction(7) end,10 end
        if useSlot(8) then return function() UseAction(8) end,11 end
        local pbag, pslot = findBagPotion()
        if pbag ~= nil then return function() VF.useBagItem(pbag, pslot) end, 10 end
        local cdSpell = findLearnedSpell(_emergencySpells)
        if cdSpell then return function() CastSpellByName(cdSpell, 1) end, 10 end
    end
    if healthy("player") < (fight and 0.52 or 0.72) then
        local spell=availableHeal()
        if spell then return function()
            healRetryAt=GetTime()+4
            CastSpellByName(spell,1)
        end,10 end
    end
    if fight and UnitCanAttack("player","target") and not UnitIsDead("target")
        and not UnitIsPlayer("target") and not UnitPlayerControlled("target")
        and (UnitIsUnit("targettarget","player") or questTarget("target") or suitable("target")) then
        local cbSpell = VF.scanMissingBuff(true)
        if cbSpell then
            return function() VF.castNeededBuff(true) end, 13
        end
        -- Slot 1 is the normal Attack ability. Never toggle it off.
        if IsAttackAction(1) and not IsCurrentAction(1) then
            return function() UseAction(1) end, 4
        end
        -- Slot 3: Battle Shout (only when buff missing) or secondary builder.
        if slot3Needed() then return function() UseAction(3) end, 6 end
        -- Slot 2: primary strike (Heroic Strike / Execute / Rend).
        if useSlot(2) then return function() UseAction(2) end, 5 end
    elseif not fight then
        local bSpell, bSelf = VF.scanMissingBuff(false)
        if bSpell then
            VF.nextBuffSpell, VF.nextBuffSelf = bSpell, bSelf
            return function() VF.castNeededBuff(false) end, 12
        end
        if questTarget("target") and healthy("player")>=0.70 and useSlot(4)
           and VF.truthy(IsActionInRange(4)) then return function() UseAction(4) end, 9 end
        if healthy("player")<0.72 then
            if useSlot(5) then return function() UseAction(5) end, 7 end
            local fbag, fslot = findBagFood()
            if fbag ~= nil then return function() VF.useBagItem(fbag, fslot) end, 7 end
        end
        if UnitPowerType("player")==0 and VF.unitPower("player")<0.40*VF.unitPowerMax("player")
            and useSlot(6) then return function() UseAction(6) end, 8 end
    end
end

-- Direct hardware-triggered commands on Row 0 cells 12..28.
local function smartCombatStrike(meleeOnly)
    if UnitIsDeadOrGhost("player") then return end
    if not UnitAffectingCombat("player") and UnitExists("target")
       and VF.isTappedOther("target") then return end
    if not UnitExists("target") or UnitIsDead("target") or not UnitCanAttack("player","target") then
        return
    end
    -- Hunter/Warlock pet auto-engage so pet holds aggro immediately (Ctrl+1 equivalent)
    if PetAttack and UnitExists("pet") and not UnitIsDead("pet") then
        PetAttack()
    end
    local now = GetTime()
    local fight = UnitAffectingCombat("player")
    -- Warrior Charge opener out of combat at 8..25 yd (even if Charge isn't on action slot 4!)
    if not meleeOnly and not fight and not inMelee() then
        if useSlot(4) and VF.truthy(IsActionInRange(4)) then
            UseAction(4)
            return
        elseif UnitPowerType("player")==1 and VF.truthy(CheckInteractDistance("target",4)) then
            if castLearned(_chargeSpells, false) then return end
        end
    end
    if IsAttackAction(1) then
        if not IsCurrentAction(1) then
            UseAction(1)
            VF.attackArmedAt = now
        elseif not fight and now - VF.attackArmedAt > 2.5 then
            -- Reset stale stuck auto-attack (e.g. left over from an evaded mob)
            UseAction(1)
            UseAction(1)
            VF.attackArmedAt = now
        end
    else
        AttackTarget()
        VF.attackArmedAt = now
    end
    -- Interrupt enemy spellcast immediately if interrupt skill is learned & ready
    if fight and targetIsCasting() then
        if castLearned(_interruptSpells, false) then return end
    end
    -- Class-aware Warrior spellbook rotation (Rage=1): Battle Shout -> Execute -> Victory/Overpower -> Rend -> Heroic Strike
    if UnitPowerType("player")==1 then
        local rage = VF.unitPower("player")
        if not hasBuff("BattleShout") and rage >= 10 then
            if slot3Needed() then UseAction(3); return end
            if castLearned(_battleShoutSpells, false) then return end
        end
        if inMelee() then
            if healthy("target") <= 0.20 and rage >= 15 and castLearned(_executeSpells, false) then return end
            if castLearned(_victorySpells, false) then return end
            if healthy("target") >= 0.50 and rage >= 10 and not hasTargetDebuff("Ability_Gouge")
               and castLearned(_rendSpells, false) then return end
            if useSlot(2) then UseAction(2); return end
            if rage >= 15 and castLearned(_heroicSpells, false) then return end
        end
        return
    end
    if slot3Needed() then
        UseAction(3)
    elseif useSlot(2) then
        UseAction(2)
    elseif not meleeOnly and useSlot(4) and VF.truthy(IsActionInRange(4)) then
        UseAction(4)
    end
end

local function smartAcquireEnemy()
    if UnitIsDeadOrGhost("player") then return end
    if not UnitAffectingCombat("player") and IsAttackAction(1) and IsCurrentAction(1) then
        UseAction(1)
        VF.attackArmedAt = 0
    end
    if UnitAffectingCombat("player") then
        -- A tab target may be a fresh bystander. Check the victim before striking.
        for i=1,8 do
            TargetNearestEnemy()
            if UnitCanAttack("player","target") and not UnitIsDead("target")
               and not UnitIsPlayer("target") and not UnitPlayerControlled("target")
               and UnitExists("targettarget") then
                if UnitIsUnit("targettarget","player") or UnitIsUnit("targettarget","pet")
                    or (UnitInParty and UnitInParty("targettarget"))
                    or (UnitInRaid and UnitInRaid("targettarget")) then return end
            end
        end
        ClearTarget()
        return
    end
    for i=1,3 do
        TargetNearestEnemy()
        if UnitExists("target") and suitable("target") and (CheckInteractDistance("target",4)==1 or CheckInteractDistance("target",4)==true) then
            return
        end
    end
    if UnitExists("target") and not UnitAffectingCombat("player") then
        ClearTarget()
    end
end

local function setupClientView()
    if SetCVar and not VF.inLockdown() then
        SetCVar("autoInteract","1")
        SetCVar("autoSelfCast","1")
        if VF.isModern then
            SetCVar("nameplateShowEnemies","1")
            SetCVar("cameraDistanceMaxZoomFactor","2.6")
        else
            SetCVar("cameraDistanceMaxFactor","2")
        end
    end
    if ShowNameplates then ShowNameplates() end
    if SetView then SetView(2) end
    if CameraZoomOut then
        for i=1,2 do CameraZoomOut(3) end
    end
    if GameTooltip then GameTooltip:Hide() end
    if not VF.isModern and not shown(WorldMapFrame) and SetMapToCurrentZone then SetMapToCurrentZone() end
end

local function useHearthstone()
    if UnitAffectingCombat("player") or UnitIsDeadOrGhost("player") then return false end
    for bag=0,4 do
        local slots = VF.bagSlots(bag)
        for slot=1,slots do
            local tex = VF.bagInfo(bag, slot)
            local link = VF.bagLink(bag, slot) or ""
            if (tex and string.find(tostring(tex), "INV_Misc_Rune_01", 1, true))
               or string.find(link, "Hearthstone", 1, true)
               or string.find(link, "炉石", 1, true) then
                local start, dur, en = VF.bagCooldown(bag, slot)
                if en ~= 0 and (start == 0 or start + dur <= GetTime()) then
                    VF.useBagItem(bag, slot)
                    return true
                end
            end
        end
    end
    return false
end

local _equipSlotMap = {
    INVTYPE_HEAD=1, INVTYPE_NECK=2, INVTYPE_SHOULDER=3, INVTYPE_CHEST=5, INVTYPE_ROBE=5,
    INVTYPE_WAIST=6, INVTYPE_LEGS=7, INVTYPE_FEET=8, INVTYPE_WRIST=9, INVTYPE_HAND=10,
    INVTYPE_CLOAK=15, INVTYPE_WEAPON=16, INVTYPE_2HWEAPON=16, INVTYPE_WEAPONMAINHAND=16,
    INVTYPE_SHIELD=17,
}

local function knownWeaponSkill(subtype)
    if not subtype or not GetNumSkillLines or not GetSkillLineInfo then return nil end
    for i=1,GetNumSkillLines() do
        local name,header,_,rank=GetSkillLineInfo(i)
        if not header and name==subtype then return tonumber(rank) end
    end
end

local function autoEquipUpgrade()
    if UnitAffectingCombat("player") or VF.inLockdown() or UnitIsDeadOrGhost("player") or shown(MerchantFrame) then return false end
    local plvl = UnitLevel("player") or 1
    for bag=0,4 do
        local slots = VF.bagSlots(bag)
        for slot=1,slots do
            local link = VF.bagLink(bag, slot)
            if link and not string.find(link, "|cff9d9d9d", 1, true) then
                local _, _, rarity, minLvl, itype, newType, _, equipLoc = GetItemInfo(link)
                local invSlot = equipLoc and _equipSlotMap[equipLoc] or nil
                if invSlot and (rarity or 0) >= 1 and minLvl and minLvl <= plvl
                   and (itype == "Armor" or itype == "Weapon" or itype=="护甲" or itype=="武器") then
                    local curLink = GetInventoryItemLink and GetInventoryItemLink("player", invSlot) or nil
                    local upgrade = (curLink == nil)
                    local offhand = GetInventoryItemLink("player",17)
                    local main = GetInventoryItemLink("player",16)
                    local incompatible = equipLoc=="INVTYPE_2HWEAPON" and offhand
                    if invSlot==17 and main then
                        local _,_,_,_,_,_,_,mainLoc=GetItemInfo(main)
                        incompatible=not mainLoc or mainLoc=="INVTYPE_2HWEAPON"
                    end
                    if not upgrade and curLink then
                        local _, _, curRar, curMin, _, oldType, _, oldLoc = GetItemInfo(curLink)
                        local compatible=invSlot~=16 or (oldType and oldType==newType)
                        if invSlot==16 and oldType and newType and oldType~=newType and oldLoc==equipLoc then
                            local oldSkill,newSkill=knownWeaponSkill(oldType),knownWeaponSkill(newType)
                            compatible=oldSkill and newSkill and newSkill>=oldSkill and newSkill>5
                        end
                        if curRar and curMin and compatible
                           and rarity>=curRar and minLvl>=curMin and (rarity>curRar or minLvl>curMin) then
                            upgrade = true
                        end
                    end
                    if upgrade and not incompatible then
                        VF.useBagItem(bag, slot)
                        return true
                    end
                end
            end
        end
    end
    return false
end

local function anyPartyAlive()
    for i=1,VF.numParty() do
        local u = "party"..i
        if UnitIsConnected(u) and not UnitIsDeadOrGhost(u) then return true end
    end
    return false
end

local function recoveryState()
    if not UnitIsGhost("player") then return 0 end
    for i=1,4 do
        local popup=VF.glob("StaticPopup"..i)
        if shown(popup) and popup.which=="RECOVER_CORPSE" then
            local button=VF.glob("StaticPopup"..i.."Button1")
            local enabled=button and button:IsEnabled()
            if enabled and enabled~=0 then return 2,button end
            return 1
        end
    end
    if GetCorpseRecoveryDelay and (GetCorpseRecoveryDelay() or 0)>0 then return 1 end
    return 0
end

local function releaseOrRez()
    if UnitIsDead("player") and not UnitIsGhost("player") then
        -- Accept teammate resurrection first if offered (dungeon/party etiquette!)
        if AcceptResurrect and shown(StaticPopup1) then
            AcceptResurrect()
        end
        -- In a party/dungeon with living teammates, wait up to 45s for healer rez before releasing spirit
        if VF.numParty() > 0 and anyPartyAlive() and VF.deadSince > 0 and (GetTime() - VF.deadSince) < 45 then
            return
        end
        if RepopMe then RepopMe() end
    elseif UnitIsGhost("player") then
        local state,button=recoveryState()
        if state==1 then return end
        if button then button:Click()
        elseif RetrieveCorpse then RetrieveCorpse() end
    end
end

local function clearAndResetUI()
    if shown(MovieFrame) and StopCinematic then StopCinematic() end
    if shown(GossipFrame) then closeDialogue() end
    if shown(QuestFrame) and DeclineQuest then DeclineQuest() end
    if shown(LootFrame) and CloseLoot then CloseLoot() end
    if shown(MerchantFrame) and CloseMerchant then CloseMerchant() end
    if not VF.inLockdown() then
        if shown(QuestLogFrame) and HideUIPanel then HideUIPanel(QuestLogFrame) end
        if shown(WorldMapFrame) and HideUIPanel then HideUIPanel(WorldMapFrame) end
        if shown(GameMenuFrame) and HideUIPanel then HideUIPanel(GameMenuFrame) end
    end
    if shown(StaticPopup1) and not UnitIsDeadOrGhost("player") then StaticPopup1:Hide() end
    local eb = VF.glob("ChatFrameEditBox") or VF.glob("ChatFrame1EditBox")
    if shown(eb) and eb.Hide then eb:Hide() end
    if GameTooltip then GameTooltip:Hide() end
    if not VF.isModern and not UnitAffectingCombat("player") then
        if IsAttackAction(1) and IsCurrentAction(1) then
            UseAction(1)
            VF.attackArmedAt = 0
        end
        ClearTarget()
    end
end

-- Only plain low-level provisions. Never click an arbitrary action or
-- use a potion just because it has a drink-like icon.
local provisions = {
    ["清凉的泉水"]=28, ["Refreshing Spring Water"]=28,
    ["冰镇牛奶"]=28, ["Ice Cold Milk"]=28, ["Melon Juice"]=28, ["果汁"]=28,
    ["魔法水"]=28, ["Conjured Water"]=28, ["魔法淡水"]=28, ["Conjured Fresh Water"]=28,
    ["粗糙的面包"]=27, ["Tough Hunk of Bread"]=27, ["新鲜出炉的面包"]=27, ["Freshly Baked Bread"]=27,
    ["硬肉干"]=27, ["Tough Jerky"]=27, ["达拉然奶酪"]=27, ["Dalaran Sharp"]=27,
    ["达纳苏斯奶酪"]=27, ["Darnassian Bleu"]=27, ["魔法面包"]=27, ["Conjured Bread"]=27,
    ["烤野猪肉"]=27, ["Roasted Boar Meat"]=27, ["Haunch of Meat"]=27, ["肉块"]=27,
}
local function countBagFood()
    local food,water=0,0
    for bag=0,4 do
        for slot=1,VF.bagSlots(bag) do
            local link=VF.bagLink(bag,slot)
            if link then
                local _,_,name=string.find(link,"%[([^%]]+)%]")
                local _,count=VF.bagInfo(bag,slot)
                if provisions[name]==27 then food=food+(count or 1) end
                if provisions[name]==28 then water=water+(count or 1) end
            end
        end
    end
    return food,water
end

local function restock(reserved)
    if not BuyMerchantItem or not GetMerchantNumItems or not GetMoney then return end
    -- Repair and sale receipts can arrive after this click. Do not rely on
    -- unconfirmed sales or spend the same coins on repair and provisions.
    local money=math.max(0,GetMoney()-reserved)
    local budget=math.min(2500,math.floor(money/4),money-200)
    if budget<=0 then return end
    local food,water=countBagFood()
    local offers={}
    for cell=27,28 do
        local count=cell==27 and food or water
        if count<5 and (cell==27 or UnitPowerType("player")==0) then
            local index,cost,pack,unlimited
            for i=1,GetMerchantNumItems() do
                local name,_,price,quantity,available,usable=GetMerchantItemInfo(i)
                if provisions[name]==cell and usable and usable~=0 and price and price>0
                    and price<=budget and (available==-1 or (available or 0)>0)
                    and (not cost or price<cost) then
                    index,cost,pack,unlimited=i,price,quantity,available==-1
                end
            end
            if index then
                table.insert(offers,{index=index,cost=cost,count=count,pack=pack,unlimited=unlimited})
            end
        end
    end
    -- Resolve contention with real prices, even when the planner only saw
    -- whole silver. Never buy for a non-mana class or exceed the shared cap.
    table.sort(offers,function(a,b)
        if a.count~=b.count then return a.count<b.count end
        return a.cost<b.cost
    end)
    local missing=(food<5 and 1 or 0)+(UnitPowerType("player")==0 and water<5 and 1 or 0)
    for i=1,VF.tlen(offers) do
        local offer=offers[i]
        if offer.cost<=budget then
            BuyMerchantItem(offer.index,1)
            budget=budget-offer.cost
            VF.stockAt=0
            missing=missing-1
        end
    end
    -- Batch a second pack only after covering every shortage, on unlimited
    -- stock with a known pack size. Both passes share the original ceiling.
    if money>=800 and missing==0 then
        for i=1,VF.tlen(offers) do
            local offer=offers[i]
            if offer.count<=1 and offer.unlimited and offer.pack and offer.pack>0
                and offer.count+2*offer.pack<=11 and offer.cost<=budget then
                BuyMerchantItem(offer.index,1)
                budget=budget-offer.cost
            end
        end
    end
end

local function isDrowning()
    if GetMirrorTimerInfo then
        for i=1,3 do
            local timer, value, maxval = GetMirrorTimerInfo(i)
            if timer == "BREATH" and maxval and maxval > 0 and value and value < maxval * 0.70 then
                return true
            end
        end
    end
    if shown(MirrorTimer1) and MirrorTimer1.timer == "BREATH" then
        return true
    end
    return false
end

-- 0 closed, 1 not a repair vendor, 2 payable, 3 insufficient, 4 clear.
local function repairState()
    if not shown(MerchantFrame) then return 0 end
    if not CanMerchantRepair or not CanMerchantRepair() then return 1 end
    if not GetRepairAllCost or not RepairAllItems then return 1 end
    local cost,canRepair = GetRepairAllCost()
    if not cost then return 1 end
    if cost<=0 then return 4 end
    if cost > GetMoney() then return 3 end
    if not canRepair or canRepair==0 then return 1 end
    return 2
end

function VF.sellGreyItems()
    if not shown(MerchantFrame) then return 0 end
    local sold = 0
    for bag=0,4 do
        local slots = VF.bagSlots(bag)
        for slot=1,slots do
            local link = VF.bagLink(bag, slot)
            if link and string.find(link, "|cff9d9d9d", 1, true) then
                VF.useBagItem(bag, slot)
                sold = sold + 1
                if sold >= 12 then break end
            end
        end
        if sold >= 12 then break end
    end
    return sold
end

local function sellGreyTrash()
    if not shown(MerchantFrame) then return false end
    local money=GetMoney()
    local reserved=0
    if repairState()==2 then
        local cost=GetRepairAllCost()
        -- Emergency maintenance has a separate command. Routine repairs
        -- must leave a buffer for the two basic supplies and the next bill.
        if cost and cost>0 and cost<=money/4 and money-cost>=400 then
            RepairAllItems()
            reserved=math.max(0,cost-(money-GetMoney()))
        end
    end
    local sold=VF.sellGreyItems()
    restock(reserved)
    if CloseMerchant then CloseMerchant() end
    return sold > 0
end

-- A trainer panel is not a merchant. Only offer abilities our rotation uses.
local function trainOne()
    if not GetNumTrainerServices or not GetTrainerServiceInfo or not GetTrainerServiceCost
       or not BuyTrainerService or UnitAffectingCombat("player") or UnitIsDeadOrGhost("player")
       or GetTime()<(VF.trainAfter or 0) then return end
    local money=GetMoney()
    local buffer=UnitPowerType("player")==0 and 400 or 300
    local budget=math.min(money-buffer,math.floor(money/3))
    for i=1,GetNumTrainerServices() do
        local name,rank,status=GetTrainerServiceInfo(i)
        if status=="available" and (_heroicSpells[name] or _rendSpells[name] or _chargeSpells[name]
           or _battleShoutSpells[name] or _interruptSpells[name] or _emergencySpells[name]
           or _victorySpells[name] or _executeSpells[name]) then
            local cost=GetTrainerServiceCost(i)
            if cost and cost>=0 and cost<=budget then
                VF.trainAfter=GetTime()+4
                BuyTrainerService(i)
                return
            end
        end
    end
end
local function lootOrDialog()
    if shown(TrainerFrame) or shown(ClassTrainerFrame) then
        trainOne()
        return
    end
    if shown(MerchantFrame) then
        sellGreyTrash()
        return
    end
    if shown(LootFrame) and GetNumLootItems()>0 then
        lootAll()
        return
    end
    local action = dialog()
    if action then
        action()
    elseif shown(QuestFrame) or shown(GossipFrame) then
        closeDialogue()
    end
end

local function restAction(cell)
    if UnitIsDeadOrGhost("player") then return end
    if cell==26 then
        DoEmote("STAND")
        return
    end
    if UnitAffectingCombat("player") or blocked() then return end
    if cell==25 then
        if IsAttackAction(1) and IsCurrentAction(1) then UseAction(1) end
        DoEmote("SIT")
        return
    end
    if cell==28 and (UnitPowerType("player")~=0 or hasBuff("Drink")) then return end
    if cell==27 and hasBuff("INV_Misc_Fork") then return end
    for bag=0,4 do
        for slot=1,VF.bagSlots(bag) do
            local link=VF.bagLink(bag,slot)
            if link then
                local _,_,name=string.find(link,"%[([^%]]+)%]")
                if name and provisions[name]==cell then
                    local _,_,locked=VF.bagInfo(bag,slot)
                    local start,duration,enabled=VF.bagCooldown(bag,slot)
                    if not locked and enabled~=0 and (start==0 or start+duration<=GetTime()) then
                        VF.useBagItem(bag,slot)
                        return
                    end
                end
            end
        end
    end
end

-- Classic Era 1.14+ official SecureActionButtonTemplate overlay layer.
-- On 1.14.x, Blizzard blocks plain Lua OnClick from calling CastSpellByName/AttackTarget/
-- TargetNearestEnemy/ClearTarget/UseContainerItem (ADDON_ACTION_BLOCKED). Mounting transparent
-- SecureActionButtonTemplate buttons over the exact cell centers of the protected ribbon slots
-- lets Python keep clicking the exact same CommandCell coordinates with 100% Blizzard-legal macros!
VF.findSpellNames = function()
    local known = {}
    if not GetNumSpellTabs or not GetSpellTabInfo then return known end
    for i=1,GetNumSpellTabs() do
        local _,_,offset,count = GetSpellTabInfo(i)
        if offset and count then
            for slot=offset+1,offset+count do
                local name = VF.spellName(slot)
                if name and name ~= "" then known[name] = true end
            end
        end
    end
    return known
end
VF.pickBagItemName = function(wantCell)
    for bag=0,4 do
        for slot=1,VF.bagSlots(bag) do
            local link = VF.bagLink(bag, slot)
            if link then
                local _,_,name = string.find(link, "%[([^%]]+)%]")
                if name and provisions[name] == wantCell then return name end
            end
        end
    end
    return nil
end
VF.buildCombatMacro = function(meleeOnly)
    local known = VF.findSpellNames()
    local lines = {}
    local function add(s) table.insert(lines, s) end
    local function addFirst(candidates, cond)
        for _, nm in ipairs(candidates) do
            if known[nm] then
                add("/cast " .. (cond or "[harm,nodead]") .. " " .. nm)
                return true
            end
        end
        return false
    end
    add("/petattack [harm,nodead]")
    add("/startattack [harm,nodead]")
    local engClass = nil
    if UnitClass then
        local _, cls = UnitClass("player")
        engClass = cls
    end
    if engClass == "WARRIOR" then
        if not meleeOnly then
            addFirst({"冲锋", "Charge"}, "[nocombat,harm,nodead]")
        end
        addFirst({"乘胜追击", "Victory Rush", "压制", "Overpower"})
        addFirst({"斩杀", "Execute"})
        addFirst({"盾击", "Shield Bash", "拳击", "Pummel"})
        addFirst({"致死打击", "Mortal Strike", "嗜血", "Bloodthirst", "撕裂", "Rend"})
        addFirst({"英勇打击", "Heroic Strike"})
    elseif engClass == "ROGUE" then
        addFirst({"脚踢", "Kick"})
        addFirst({"邪恶攻击", "Sinister Strike", "背刺", "Backstab"})
        addFirst({"剔骨", "Eviscerate"})
    elseif engClass == "PALADIN" then
        -- Permanent Aura / Blessing / Seal are maintained proactively by dedicated Buff cells (6 & 9)
        -- based on real UnitBuff expiration timers, so Strike never spams Seal or burns mana!
        local judge = (known["审判"] and "审判") or (known["Judgement"] and "Judgement") or nil
        if judge then
            add("/cast [harm,nodead] " .. judge)
        end
    elseif engClass == "HUNTER" then
        if not meleeOnly then
            addFirst({"奥术射击", "Arcane Shot", "毒蛇钉刺", "Serpent Sting"})
        end
        addFirst({"猛禽一击", "Raptor Strike", "猫鼬撕咬", "Mongoose Bite"})
    elseif engClass == "MAGE" then
        addFirst({"火焰冲击", "Fire Blast"})
        addFirst({"寒冰箭", "Frostbolt", "火球术", "Fireball"})
    elseif engClass == "PRIEST" then
        addFirst({"暗言术：痛", "Shadow Word: Pain"})
        addFirst({"心灵震爆", "Mind Blast", "惩击", "Smite"})
    elseif engClass == "WARLOCK" then
        addFirst({"腐蚀术", "Corruption", "痛苦诅咒", "Curse of Agony"})
        addFirst({"献祭", "Immolate", "暗影箭", "Shadow Bolt"})
    elseif engClass == "SHAMAN" then
        addFirst({"地震术", "Earth Shock", "烈焰震击", "Flame Shock"})
        addFirst({"闪电箭", "Lightning Bolt"})
    elseif engClass == "DRUID" then
        addFirst({"月火术", "Moonfire", "愤怒", "Wrath", "爪击", "Claw", "槌击", "Maul"})
    end
    if VF.tlen(lines) <= 2 and engClass ~= "PALADIN" then
        add("/click ActionButton2")
    end
    return table.concat(lines, "\n")
end
VF.buildHealMacro = function(forParty)
    local known = VF.findSpellNames()
    local order = {
        "圣光术", "Holy Light", "快速治疗", "Flash Heal", "次级治疗术", "Lesser Heal",
        "治疗波", "Healing Wave", "治疗之触", "Healing Touch",
    }
    for _, nm in ipairs(order) do
        if known[nm] then
            if forParty then
                return "/cast [@party1,help,nodead][@party2,help,nodead][@player] " .. nm
            end
            return "/cast [@player] " .. nm
        end
    end
    return ""
end
VF.refreshSecureMacros = function()
    if not VF.isModern then return end
    if VF.inLockdown() then
        VF.secureDirty = true
        return
    end
    VF.secureDirty = false
    local btns = VF.secureBtns
    if not btns then return end
    if btns[12] then btns[12]:SetAttribute("macrotext", VF.buildCombatMacro(false)) end
    if btns[24] then btns[24]:SetAttribute("macrotext", VF.buildCombatMacro(true)) end
    if btns[13] then btns[13]:SetAttribute("macrotext", "/targetenemy [noharm][dead]") end
    if btns[15] then btns[15]:SetAttribute("macrotext", "/targetfriend") end
    if btns[17] then btns[17]:SetAttribute("macrotext", "/stopattack [nocombat]\n/cleartarget [nocombat]") end
    if btns[19] then btns[19]:SetAttribute("macrotext", "/stopattack") end
    if btns[20] then btns[20]:SetAttribute("macrotext", VF.buildHealMacro(true)) end
    if btns[21] then btns[21]:SetAttribute("macrotext", "/use 炉石\n/use Hearthstone") end
    if btns[25] then btns[25]:SetAttribute("macrotext", "/stopattack\n/sit") end
    if btns[26] then btns[26]:SetAttribute("macrotext", "/stand") end
    local foodName = VF.pickBagItemName(27)
    if btns[27] then
        btns[27]:SetAttribute("macrotext", foodName and ("/use " .. foodName) or "/click ActionButton5")
    end
    local waterName = VF.pickBagItemName(28)
    if btns[28] then
        btns[28]:SetAttribute("macrotext", waterName and ("/use " .. waterName) or "/click ActionButton6")
    end
    if btns[10] then
        local hm = VF.buildHealMacro(false)
        btns[10]:SetAttribute("macrotext", (hm ~= "" and (hm .. "\n") or "") .. "/click ActionButton7")
    end
    if btns[11] then btns[11]:SetAttribute("macrotext", "/click ActionButton8") end
    local bSpell, bSelf = VF.scanMissingBuff(false)
    local cbSpell, cbSelf = VF.defaultCombatBuff()
    if btns[6] then
        local useB = bSpell or cbSpell
        local useSelf = bSpell and bSelf or cbSelf
        btns[6]:SetAttribute("macrotext", VF.buffMacroText(useB, useSelf))
        VF.lastBuffMacroSpell = useB
    end
    if btns[9] then
        btns[9]:SetAttribute("macrotext", VF.buffMacroText(cbSpell, cbSelf))
        VF.lastCombatBuffMacroSpell = cbSpell
    end
end
VF.layoutSecureButtons = function()
    if not VF.isModern or VF.inLockdown() then return end
    local btns = VF.secureBtns
    if not btns then return end
    local h = VF.legacyMode and size or (VF.v3Size * 2 + VF.v3Gap)
    local leftCenter = VF.v3Size * 0.5
    local span = (VF.v3Cols - 1) * VF.v3Size
    local cellW = VF.legacyMode and size or (span / 30)
    for cell, b in pairs(btns) do
        b:ClearAllPoints()
        local cx = VF.legacyMode and (cell * size + size * 0.5) or (leftCenter + span * (cell / 30))
        b:SetWidth(cellW)
        b:SetHeight(h)
        b:SetPoint("TOPLEFT", f, "TOPLEFT", cx - cellW * 0.5, 0)
        b:Show()
    end
end
VF.initSecureButtons = function()
    if not VF.isModern or VF.inLockdown() then return end
    local protectedCells = {6, 9, 10, 11, 12, 13, 15, 17, 19, 20, 21, 24, 25, 26, 27, 28}
    for _, cell in ipairs(protectedCells) do
        local ok, btn = pcall(CreateFrame, "Button", "VisorFieldSec" .. cell, f, "SecureActionButtonTemplate")
        if ok and btn then
            btn:SetAttribute("type", "macro")
            if btn.RegisterForClicks then btn:RegisterForClicks("AnyDown", "AnyUp") end
            btn:SetFrameStrata("TOOLTIP")
            if f.GetFrameLevel and btn.SetFrameLevel then btn:SetFrameLevel(f:GetFrameLevel() + 5) end
            if cell == 12 or cell == 24 then
                btn:SetScript("PostClick", function()
                    VF.strikeSeq = VF.mod((VF.strikeSeq or 0) + 1, 8)
                end)
            elseif cell == 17 then
                btn:SetScript("PostClick", function()
                    clearAndResetUI()
                end)
            end
            VF.secureBtns[cell] = btn
        end
    end
    VF.layoutSecureButtons()
    VF.refreshSecureMacros()
end

f:SetScript("OnClick",function()
    local x=GetCursorPosition()/f:GetEffectiveScale()-f:GetLeft()
    local cell
    if VF.legacyMode then
        cell=math.floor(x/size)
    else
        local leftCenter = VF.v3Size * 0.5
        local span = (VF.v3Cols - 1) * VF.v3Size
        cell=math.floor(((x - leftCenter) / span) * 30 + 0.5)
    end
    if cell>=1 and cell<=11 then
        if VF.isModern and cell>=4 then return end
        if cell==6 then
            if VF.castNeededBuff(false) then return end
        elseif cell==9 then
            if VF.castNeededBuff(true) then return end
        end
        local action,mode=context()
        if action and mode==VF.lastMode and cell==mode and (mode~=2 or VF.sameDialog()) then action() end
    elseif cell==12 then
        VF.strikeSeq=VF.mod((VF.strikeSeq or 0)+1,8)
        if not VF.isModern then smartCombatStrike() end
    elseif cell==13 then
        if not VF.isModern then smartAcquireEnemy() end
    elseif cell==14 then
        setupClientView()
    elseif cell==15 then
        if not VF.isModern and TargetNearestFriend then TargetNearestFriend() end
    elseif cell==16 then
        releaseOrRez()
    elseif cell==17 then
        clearAndResetUI()
    elseif cell==18 then
        lootOrDialog()
    elseif cell==20 then
        if not VF.isModern then healParty() end
    elseif cell==21 then
        if not VF.isModern then useHearthstone() end
    elseif cell==29 and VF.switchObjective then
        VF.switchObjective()
    elseif cell>=25 and cell<=28 then
        if not VF.isModern then restAction(cell) end
    elseif cell==24 then
        if not VF.isModern and inMelee() and suitable("target") and questTarget("target") then
            VF.strikeSeq=VF.mod((VF.strikeSeq or 0)+1,8)
            smartCombatStrike(true)
        end
    elseif cell==23 then
        local state=repairState()
        if state==2 and RepairAllItems then RepairAllItems()
        elseif state==3 then VF.sellGreyItems() end
    elseif cell==22 then
        autoEquipUpgrade()
    elseif cell==19 and not VF.isModern and IsAttackAction(1) and IsCurrentAction(1) then
        UseAction(1)
    end
end)

-- Separate logical rows carry coordinates, vitals, and extended v2 telemetry.
-- In v3 mode (default), logical bits are flushed into the 2-row RGB top-center ribbon and
-- legacy 14-row textures stay hidden so player HP/MP bars are 100% unobstructed.
local function dataRow(count,top)
    local row={_bits={}, _count=count}
    for i=1,count do row._bits[i]=0 end
    for i=1,count+2 do
        local t=f:CreateTexture(nil,"OVERLAY")
        t:SetWidth(size)
        t:SetHeight(size)
        t:SetPoint("TOPLEFT",f,"TOPLEFT",(i-1)*size,top)
        row[i]=t
    end
    VF.setColor(row[1],1,0,1)
    VF.setColor(row[count+2],0,1,1)
    table.insert(VF.legacyRows, row)
    return row
end
local step = size + rowGap
VF.nav       = dataRow(40, -step)
VF.stats     = dataRow(19, -2*step)
VF.ext       = dataRow(36, -3*step)
VF.mission   = dataRow(12, -4*step)
VF.threat    = dataRow(16, -5*step)
VF.logistics = dataRow(16, -6*step)
VF.outcomes = dataRow(46, -7*step)
VF.quest = dataRow(24, -8*step)
-- Row 5 (32 bits, OPTIONAL): manual guide spot. The player walks to the quest's mob field and types
-- /vf wp; the controller then has an exact destination instead of guessing from the 3D frame.
--   magic(8)=178 + map_x(12) + map_y(12), 0/0 = "no guide".
VF.guide = dataRow(32, -9*step)
VF.guideX, VF.guideY = 0, 0
-- Row 9 (24 bits, OPTIONAL): how much of the tracked quest is actually LEFT.
-- readMission() only reports a coarse route code, so the controller could tell "a quest wants
-- kills" but never "there are still 7 of them", which is what separates a live mob field from a
-- spot we already cleared. The quest log already has that number: GetQuestLogLeaderBoard returns
-- "断骨骷髅：3/10" and we simply stopped throwing it away.
--   magic(8)=179 + remaining(6) + quest_key(7) + kill_objective(1) + tracked(1) + second stage(1)
-- quest_key is a cheap hash of the quest title: it lets the controller keep a separate learned
-- spawn map per quest even when the title is not in readMission()'s hardcoded route table.
VF.objective = dataRow(24, -10*step)
VF.maintenance = dataRow(16, -11*step)
-- Sample id distinguishes duplicate captures from an even number of beat flips.
VF.feedback = dataRow(32, -12*step)
VF.strategy = dataRow(32, -13*step)
VF.sampleSeq, VF.targetSeq, VF.errorSeq, VF.errorKind = 0,0,0,0
VF.v3Rows = {
    {bits=VF.r0bits, count=29},
    {bits=VF.nav._bits, count=40},
    {bits=VF.stats._bits, count=19},
    {bits=VF.ext._bits, count=36},
    {bits=VF.mission._bits, count=12},
    {bits=VF.threat._bits, count=16},
    {bits=VF.logistics._bits, count=16},
    {bits=VF.outcomes._bits, count=46},
    {bits=VF.quest._bits, count=24},
    {bits=VF.guide._bits, count=32},
    {bits=VF.objective._bits, count=24},
    {bits=VF.maintenance._bits, count=16},
    {bits=VF.feedback._bits, count=32},
    {bits=VF.strategy._bits, count=32},
}

function VF.applyLayout()
    if VF.inLockdown() then return end
    f:ClearAllPoints()
    VF.nextMissionRead = 0
    if VF.legacyMode then
        f:SetWidth(31 * size)
        f:SetHeight(size)
        f:SetPoint("TOPLEFT", UIParent, "TOPLEFT", 4, -4)
        for i=1,31 do if VF.cells[i].Show then VF.cells[i]:Show() end end
        for _,row in ipairs(VF.legacyRows) do
            for i=1,row._count+2 do if row[i].Show then row[i]:Show() end end
        end
        for i=1,VF.v3Cols do
            if VF.v3RowA[i].Hide then VF.v3RowA[i]:Hide() end
            if VF.v3RowB[i].Hide then VF.v3RowB[i]:Hide() end
        end
        if VF.v3Bg and VF.v3Bg.Hide then VF.v3Bg:Hide() end
        if VF.hud and VF.hud.Hide then VF.hud:Hide() end
    else
        f:SetWidth(VF.v3Cols * VF.v3Size)
        f:SetHeight(VF.v3Size * 2 + VF.v3Gap)
        f:SetPoint("TOP", UIParent, "TOP", 132, VF.topOffsetY())
        for i=1,31 do if VF.cells[i].Hide then VF.cells[i]:Hide() end end
        for _,row in ipairs(VF.legacyRows) do
            for i=1,row._count+2 do if row[i].Hide then row[i]:Hide() end end
        end
        if VF.v3Bg and VF.v3Bg.Show then VF.v3Bg:Show() end
        for i=1,VF.v3Cols do
            if VF.v3RowA[i].Show then VF.v3RowA[i]:Show() end
            if VF.v3RowB[i].Show then VF.v3RowB[i]:Show() end
        end
        if VF.hud then
            if VF.hudVisible then
                if VF.hud.Show then VF.hud:Show() end
            else
                if VF.hud.Hide then VF.hud:Hide() end
            end
        end
    end
    VF.layoutSecureButtons()
end

function VF.flushCompactV3()
    if VF.legacyMode then return end
    local bits = VF.v3Bits
    -- 8-bit magic 0xA5 = 165 (LSB first: 1,0,1,0,0,1,0,1)
    bits[1]=1; bits[2]=0; bits[3]=1; bits[4]=0; bits[5]=0; bits[6]=1; bits[7]=0; bits[8]=1
    local pos = 8
    for _,spec in ipairs(VF.v3Rows) do
        local rb = spec.bits
        for i=1,spec.count do
            pos = pos + 1
            bits[pos] = (rb[i] == 1) and 1 or 0
        end
    end
    -- 8-bit XOR checksum across all 48 bytes (bits 1..382)
    local x1,x2,x3,x4,x5,x6,x7,x8 = 0,0,0,0,0,0,0,0
    for i=1,pos do
        if bits[i] == 1 then
            local lane = VF.mod(i - 1, 8)
            if lane==0 then x1=1-x1
            elseif lane==1 then x2=1-x2
            elseif lane==2 then x3=1-x3
            elseif lane==3 then x4=1-x4
            elseif lane==4 then x5=1-x5
            elseif lane==5 then x6=1-x6
            elseif lane==6 then x7=1-x7
            else x8=1-x8 end
        end
    end
    bits[383]=x1; bits[384]=x2; bits[385]=x3; bits[386]=x4
    bits[387]=x5; bits[388]=x6; bits[389]=x7; bits[390]=x8
    -- Paint Row A (bits 1..195) & Row B (bits 196..390), 3 bits per RGB cell
    for ci=0,64 do
        local oa = ci * 3 + 1
        VF.setColor(VF.v3RowA[ci + 3], bits[oa], bits[oa + 1], bits[oa + 2])
        local ob = 195 + ci * 3 + 1
        VF.setColor(VF.v3RowB[ci + 3], bits[ob], bits[ob + 1], bits[ob + 2])
    end
    -- Update sleek human-readable mini status bar
    if VF.hudVisible and VF.hudText then
        local inCombat = UnitAffectingCombat("player")
        local isDead = UnitIsDeadOrGhost("player")
        local pType = UnitPowerType("player")
        local pLbl = (pType == 1 and "怒") or (pType == 3 and "能") or "蓝"
        local stLbl = isDead and "已死亡" or (inCombat and "战斗" or "脱战")
        if VF.hudDot then
            if isDead then VF.setColor(VF.hudDot,0.65,0.65,0.70,0.95)
            elseif inCombat then VF.setColor(VF.hudDot,0.95,0.28,0.28,0.95)
            else VF.setColor(VF.hudDot,0.25,0.90,0.45,0.95) end
        end
        local remStr = VF.lastObjectiveRem and string.format(" | 任剩%d", VF.lastObjectiveRem) or ""
        VF.hudText:SetText(string.format(
            "VF %.1f,%.1f | 血%d%% %s%d%% | Lv%d(%d%%) | %s%s | 包%d",
            (VF.lastX or 0)*100, (VF.lastY or 0)*100,
            VF.lastHP or 100, pLbl, VF.lastMP or 0,
            VF.lastLvl or 1, VF.lastXP or 0, stLbl, remStr, VF.lastFreeSlots or 0
        ))
    end
end

VF.initSecureButtons()
VF.applyLayout()

-- Which quest deserves the next hour: the LOWEST-level unfinished quest, plus whether any of its
-- objectives is a "kill N of X" (the controller then prefers quest-flagged mobs over random trash).
local function readQuestPlan()
    local minLvl, n, killPending = 0, 0, false
    for q=1,GetNumQuestLogEntries() do
        local title,lvl,_,header,_,complete=GetQuestLogTitle(q)
        if title and not header and complete~=1 then
            n = n + 1
            local lv = tonumber(lvl) or 0
            if lv > 0 and (minLvl == 0 or lv < minLvl) then minLvl = lv end
            for j=1,GetNumQuestLeaderBoards(q) do
                local text,kind,done = GetQuestLogLeaderBoard(j,q)
                if text and not done and kind=="monster" then killPending = true end
            end
        end
    end
    return math.min(63,minLvl), math.min(15,n), killPending
end
local function readLogistics()
    local freeSlots = 0
    local hasGrey = false
    for bag=0,4 do
        local slots = VF.bagSlots(bag)
        for slot=1,slots do
            local tex = VF.bagInfo(bag, slot)
            if not tex then
                freeSlots = freeSlots + 1
            elseif not hasGrey then
                local link = VF.bagLink(bag, slot)
                if link and string.find(link, "|cff9d9d9d", 1, true) then
                    hasGrey = true
                end
            end
        end
    end
    local lowDur = false
    if GetInventoryAlertStatus then
        -- Vanilla DurabilityFrame uses numeric alert indices, yellow=3, red=4.
        for inv=1,11 do
            local st = GetInventoryAlertStatus(inv)
            if st and st >= 3 then
                lowDur = true
                break
            end
        end
    end
    return math.min(31, freeSlots), hasGrey, lowDur
end
local function targetThreatPercent()
    if not UnitAffectingCombat("player") or not UnitExists("targettarget")
       or not UnitIsPlayer("targettarget") or UnitIsUnit("targettarget","player")
       or not UnitIsFriend("player","targettarget") then return 255 end
    local meter=klhtm
    if not meter or not meter.target or not meter.table or not meter.target.mastertarget
       or meter.target.mastertarget~=UnitName("target") then return 255 end
    local entries=meter.table.raiddata
    if not entries then return 255 end
    local mine,holder=entries[UnitName("player")],entries[UnitName("targettarget")]
    if type(mine)~="number" or type(holder)~="number" or holder<=0 then return 255 end
    local gain=inMelee() and 1.10 or 1.30
    return math.min(254,math.max(0,math.floor(100*mine/(gain*holder)+0.5)))
end
local function readMission()
    -- WHAT KIND of work is open, read from the log's own structure.
    --
    -- The previous version matched seven hand-typed quest titles and returned a per-quest route
    -- code (1..7). That is content, not capability: any quest outside those seven came back as 15
    -- and the controller had nothing to act on, and a quest whose title was spelled slightly
    -- differently silently lost its routing. Structure is the same for every quest in every
    -- locale, so it needs no table at all:
    --   0  = nothing unfinished in the log
    --   11 = at least one open "slay N of X" objective
    --   12 = at least one open "collect N of X" objective
    --   13 = a finished quest waiting to be handed in
    --   15 = unfinished quest(s) whose objectives carry no recognisable kind
    -- Which quest to work on is NOT decided here: row 5 (readQuestPlan) reports the lowest level
    -- and row 6 (readObjective) the real remaining count plus a hash of the title, which is what
    -- keys the controller's learned spawn map.
    local anyOpen, kill, item, handedIn = false, false, false, false
    for q=1,GetNumQuestLogEntries() do
        local title,_,_,header,_,complete = GetQuestLogTitle(q)
        if title and not header then
            if complete then
                handedIn = true
            else
                local open = 0
                for j=1,GetNumQuestLeaderBoards(q) do
                    local text,kind,done = GetQuestLogLeaderBoard(j,q)
                    if text and not done then
                        open = open + 1
                        if kind=="monster" then kill = true
                        elseif kind=="item" then item = true end
                    end
                end
                if open > 0 then anyOpen = true end
            end
        end
    end
    if kill then return 11 end
    if item then return 12 end
    if anyOpen then return 15 end
    if handedIn then return 13 end
    return 0
end

-- Real remaining work of the tracked quest (the same quest readMission() builds its code from).
-- Returns remaining kill/item counts, a stable key for the quest title, whether any open objective
-- is a "slay" one, and whether the log holds an unfinished quest at all.
local routeGroup = {[9]=1,[57]=1,[106]=2,[13]=2,[69]=3,[126]=4,[19]=4,[24]=5}
local routeByDelivery = {[3]=69,[4]=24,[5]=106,[6]=9,[7]=57,[9]=126}
local function questKeyOf(title)
    if not title or title=="" then return 0 end
    local known=routeByDelivery[turninTitles[title]]
    if known then return known end
    local sum = 0
    for i=1,string.len(title) do
        sum = VF.mod(sum * 31 + (string.byte(title, i) or 0), 127)
    end
    -- Unknown titles must never accidentally select a reserved route.
    while routeGroup[sum+1] do sum=VF.mod(sum+1,127) end
    return sum + 1
end
-- Offer only a known route with an open objective. Never change log selection
-- while reading. An explicit command must still match the advertised title.
local function alternative()
    if not trackedTitle then return end
    local current=questKeyOf(normalizeTitle(trackedTitle))
    local best, name, key, bestScore
    for q=1,GetNumQuestLogEntries() do
        local title,lv,_,header,_,complete=GetQuestLogTitle(q)
        if title and not header and complete~=1 and title~=trackedTitle then
            local k=questKeyOf(normalizeTitle(title))
            if routeGroup[k] and k~=24 and k~=current and turninTitles[normalizeTitle(title)] then
                for j=1,GetNumQuestLeaderBoards(q) do
                    local text,kind,done=GetQuestLogLeaderBoard(j,q)
                    if text and not done then
                        local score=(routeGroup[current]==routeGroup[k] and 100 or 0)-(tonumber(lv) or 0)
                        if not bestScore or score>bestScore then
                            best,name,key,bestScore=q,title,k,score
                        end
                        break
                    end
                end
            end
        end
    end
    return best,name,key
end
VF.switchObjective=function()
    if not VF.offer or UnitAffectingCombat("player") or UnitIsDeadOrGhost("player")
       or blocked() or GetTime()<(VF.switchAfter or 0) then return end
    local index,name=alternative()
    if index and name==VF.offer and GetQuestLogTitle(trackedIndex)==trackedTitle then
        trackedIndex,trackedTitle=index,name
        questCache={}
        VF.offer=nil
        VF.switchAfter=GetTime()+10
    end
end
local function readObjective()
    -- Report the lowest-level unfinished quest that ACTUALLY HAS open objectives, not simply the
    -- lowest-level unfinished one. A quest can sit in the log with nothing to hand in (generic
    -- "TODO" / "find out what happened" entries, or a quest whose goals are tracked elsewhere);
    -- reporting its counter as 0 made the controller see "no work left, but no progress either"
    -- and re-run its empty-spot logic forever while a second quest was happily asking for kills.
    local pick, pickLvl, pickKill = nil, nil, false
    local rem, slots, kill, tracked, key = 0, 0, false, false, 0
    for q=1,GetNumQuestLogEntries() do
        local title,qLvl,_,header,_,complete=GetQuestLogTitle(q)
        if title and not header and complete~=1 then
            local open, hasKill = 0, false
            for j=1,GetNumQuestLeaderBoards(q) do
                local text,kind,done=GetQuestLogLeaderBoard(j,q)
                if text and not done then
                    open = open + 1
                    if kind=="monster" then hasKill=true end
                end
            end
            if open > 0 then
                local lv = tonumber(qLvl) or 0
                -- A newly accepted quest must not displace unfinished work.
                if title==trackedTitle then pick=q; break end
                if pick == nil or (lv > 0 and (pickLvl == nil or lv < pickLvl))
                   or (lv==pickLvl and hasKill and not pickKill) then
                    pick, pickLvl, pickKill = q, (lv > 0 and lv or nil), hasKill
                end
            end
        end
    end
    trackedIndex = pick
    marlaActive, hasRemains, spiderStage = false, false, nil
    if pick == nil then
        trackedTitle = nil
        return 0, 0, false, false
    end
    local title = GetQuestLogTitle(pick)
    if trackedTitle~=title then questCache={} end
    trackedTitle = title
    tracked, key = true, questKeyOf(normalizeTitle(title))
    local code = turninTitles[normalizeTitle(title)]
    marlaActive = code==9
    if marlaActive then hasRemains = carryingRemains() end
    for j=1,GetNumQuestLeaderBoards(pick) do
        local text,kind,done=GetQuestLogLeaderBoard(j,pick)
        if text and not done then
            slots = slots + 1
            if code==5 and kind=="monster" then
                if string.find(text,"小夜行蜘蛛",1,true) or string.find(text,"Young Night Web Spider",1,true) then
                    spiderStage = "young"
                elseif not spiderStage then spiderStage = "adult" end
            end
            if kind=="monster" then kill = true end
            -- Vanilla renders a counted objective as "name：3/10"; objectives without
            -- counters ("talk to X") still need doing, so count them as one unit.
            local _,_,cur,tot = string.find(text, "(%d+)%s*/%s*(%d+)")
            if cur and tot then
                rem = rem + math.max(0, (tonumber(tot) or 0) - (tonumber(cur) or 0))
            else
                rem = rem + 1
            end
        end
    end
    if marlaActive then kill = not hasRemains end
    local nowT = GetTime()
    if UnitExists("target") and UnitCanAttack("player", "target") then
        local tn = UnitName("target")
        if tn and tn ~= "" then
            VF.lastMobName = tn
            VF.lastMobAt = nowT
        end
    end
    if tracked and key > 0 then
        if VF.lastRemKey == key and VF.lastRem ~= nil and rem < VF.lastRem
           and VF.lastMobName and (nowT - (VF.lastMobAt or 0)) <= 10.0 and trackedTitle then
            VF.learnedDrops[VF.lastMobName] = trackedTitle
            questCache = {}
        end
        VF.lastRemKey = key
        VF.lastRem = rem
    end
    return math.min(63,rem), key, kill, tracked, hasRemains or spiderStage=="adult"
end

local function numberAt(row,offset,width,value)
    value = math.max(0, math.floor(value or 0))
    local rb = row._bits
    for b=1,width do
        local v=VF.mod(value,2)
        if rb then rb[offset+b-1]=v end
        if VF.legacyMode then VF.setColor(row[offset+b],v,v,v) end
        value=math.floor(value/2)
    end
end

local function bitAt(row,offset,flag)
    local v = flag and 1 or 0
    if row._bits then row._bits[offset]=v end
    if VF.legacyMode then VF.setColor(row[offset+1],v,v,v) end
end

VF.playerPos = function()
    if VF.isModern then
        local mapID = C_Map.GetBestMapForUnit("player")
        if mapID then
            local pos = C_Map.GetPlayerMapPosition(mapID, "player")
            if pos then
                local px, py = pos:GetXY()
                return px or 0, py or 0
            end
        end
        return 0, 0
    end
    local x,y=GetPlayerMapPosition("player")
    if (not x or x==0) and (not y or y==0) and not shown(WorldMapFrame) and SetMapToCurrentZone then
        local now=GetTime()
        if now-VF.lastMapSync>3 then
            VF.lastMapSync=now
            SetMapToCurrentZone()
            x,y=GetPlayerMapPosition("player")
        end
    end
    return x or 0, y or 0
end
VF.corpsePos = function()
    if VF.isModern and C_DeathInfo and C_DeathInfo.GetCorpseMapPosition then
        local mapID = C_Map.GetBestMapForUnit("player")
        if mapID then
            local pos = C_DeathInfo.GetCorpseMapPosition(mapID)
            if pos then
                local cx, cy = pos:GetXY()
                return cx or 0, cy or 0
            end
        end
        return 0, 0
    end
    local cx, cy = 0, 0
    if GetCorpseMapPosition then
        cx, cy = GetCorpseMapPosition()
    end
    if (not cx or cx==0) and (not cy or cy==0) and not shown(WorldMapFrame) and SetMapToCurrentZone then
        local now=GetTime()
        if now-VF.lastMapSync>3 then
            VF.lastMapSync=now
            SetMapToCurrentZone()
            cx, cy = GetCorpseMapPosition()
        end
    end
    return cx or 0, cy or 0
end

local function mapFix()
    local x,y=VF.playerPos()
    VF.lastX = x or 0
    VF.lastY = y or 0
    local zone=GetRealZoneText() or ""
    local hash=0
    for i=1,string.len(zone) do hash=VF.mod(hash*31+string.byte(zone,i),65536) end
    numberAt(VF.nav,1,16,hash)
    numberAt(VF.nav,17,12,math.floor((x or 0)*4095+.5))
    numberAt(VF.nav,29,12,math.floor((y or 0)*4095+.5))
end

local events=CreateFrame("Frame")
local function regEv(name)
    pcall(events.RegisterEvent, events, name)
end
for _,name in ipairs({
    "ADDON_LOADED","PLAYER_ENTERING_WORLD","ZONE_CHANGED_NEW_AREA","PLAYER_TARGET_CHANGED",
    "UI_ERROR_MESSAGE","CHAT_MSG_SPELL_CREATURE_VS_SELF_DAMAGE",
    "CHAT_MSG_SPELL_CREATURE_VS_CREATURE_BUFF","CHAT_MSG_COMBAT_XP_GAIN",
    "START_LOOT_ROLL","LOOT_OPENED","LOOT_BIND_CONFIRM","PLAYER_DEAD","PLAYER_ALIVE",
    "SPELLS_CHANGED","LEARNED_SPELL_IN_TAB","BAG_UPDATE","PLAYER_REGEN_ENABLED",
    "SPELLCAST_START","SPELLCAST_STOP","SPELLCAST_FAILED","SPELLCAST_INTERRUPTED",
    "SPELLCAST_CHANNEL_START","SPELLCAST_CHANNEL_STOP",
    "UNIT_SPELLCAST_START","UNIT_SPELLCAST_STOP","UNIT_SPELLCAST_FAILED",
    "UNIT_SPELLCAST_INTERRUPTED","UNIT_SPELLCAST_CHANNEL_START","UNIT_SPELLCAST_CHANNEL_STOP",
}) do regEv(name) end
events:SetScript("OnEvent",function(self, ev, a1, a2)
    local evName = ev or event
    local arg1 = a1 or arg1
    local arg2 = a2 or arg2
    if evName=="ADDON_LOADED" then
        if VF.isModern and (arg1=="VisorField" or arg1=="CleanScreen" or arg1=="CinderPanel") then
            VF.keepVisible()
            VF.applyLayout()
        end
    elseif evName=="PLAYER_ENTERING_WORLD" or evName=="ZONE_CHANGED_NEW_AREA" then
        VF.castingUntil=0
        VF.errFacingUntil, VF.errRangeUntil, VF.errLosUntil = 0, 0, 0
        if not VF.isModern and not shown(WorldMapFrame) and SetMapToCurrentZone then SetMapToCurrentZone() end
        if VF.isModern then
            VF.keepVisible()
            VF.applyLayout()
            VF.refreshSecureMacros()
        end
    elseif evName=="SPELLS_CHANGED" or evName=="LEARNED_SPELL_IN_TAB" or evName=="BAG_UPDATE" or evName=="PLAYER_REGEN_ENABLED" then
        if VF.isModern then VF.refreshSecureMacros() end
    elseif evName=="CHAT_MSG_COMBAT_XP_GAIN" then
        VF.combatCredits=VF.mod(VF.combatCredits+1,65536)
    elseif evName=="PLAYER_DEAD" then
        VF.deadSince = GetTime()
    elseif evName=="PLAYER_ALIVE" then
        if not UnitIsDeadOrGhost("player") then VF.deadSince = 0 end
    elseif evName=="START_LOOT_ROLL" then
        -- Party loot roll etiquette: NEVER ninja-Need; safely Greed (2) so party drops don't clutter UI
        if arg1 and RollOnLoot then
            RollOnLoot(arg1, 2)
        end
    elseif evName=="LOOT_OPENED" then
        lootAll()
    elseif evName=="LOOT_BIND_CONFIRM" then
        if arg1 and ConfirmLootSlot then ConfirmLootSlot(arg1) end
        if shown(StaticPopup1) and StaticPopup1Button1 and StaticPopup1Button1.Click then
            StaticPopup1Button1:Click()
        end
    elseif evName=="PLAYER_TARGET_CHANGED" then
        VF.targetSeq=VF.mod(VF.targetSeq+1,256)
        VF.errFacingUntil, VF.errRangeUntil, VF.errLosUntil = 0, 0, 0
        VF.attackArmedAt = 0
        VF.targetCastUntil = 0
    elseif evName=="CHAT_MSG_SPELL_CREATURE_VS_SELF_DAMAGE" or evName=="CHAT_MSG_SPELL_CREATURE_VS_CREATURE_BUFF" then
        if arg1 and UnitExists("target") then
            local tname = UnitName("target")
            if tname and string.find(arg1, tname, 1, true)
               and (string.find(arg1, "begins to cast", 1, true) or string.find(arg1, "开始施放", 1, true)) then
                VF.targetCastUntil = GetTime() + 2.2
            end
        end
    elseif evName=="UI_ERROR_MESSAGE" then
        -- 1.12 passes (message); 1.14 passes (errorType, message)!
        local errMsg = (type(arg2) == "string" and arg2) or (type(arg1) == "string" and arg1) or nil
        if errMsg and UnitExists("target") and not UnitIsDead("target") then
            local now=GetTime()
            local low=string.lower(errMsg)
            local kind=0
            if string.find(errMsg,"面对",1,true) or string.find(errMsg,"面朝",1,true)
               or string.find(errMsg,"背对",1,true) or string.find(errMsg,"前方",1,true)
               or string.find(low,"facing",1,true) or string.find(low,"wrong way",1,true)
               or string.find(low,"in front",1,true) or string.find(low,"behind",1,true) then
                VF.errFacingUntil=now+0.9
                kind=1
            elseif string.find(errMsg,"太近",1,true) or string.find(errMsg,"过近",1,true)
               or string.find(low,"too close",1,true) then
                -- A minimum-range warning must never cause another forward step.
                VF.errRangeUntil=0
            elseif string.find(errMsg,"视野",1,true) or string.find(errMsg,"视线",1,true)
               or string.find(low,"sight",1,true) then
                VF.errLosUntil=now+1.6
                kind=3
            elseif string.find(errMsg,"距离",1,true) or string.find(errMsg,"太远",1,true)
               or string.find(errMsg,"范围",1,true) or string.find(low,"range",1,true)
               or string.find(low,"too far",1,true) then
                VF.errRangeUntil=now+1.6
                kind=2
            end
            if kind~=0 then
                VF.errorKind=kind
                VF.errorSeq=VF.mod(VF.errorSeq+1,64)
            end
        end
    elseif evName=="SPELLCAST_START" then
        VF.castingUntil=GetTime()+(tonumber(arg2) or 1000)/1000+0.25
    elseif evName=="SPELLCAST_CHANNEL_START" then
        VF.castingUntil=GetTime()+(tonumber(arg1) or 1000)/1000+0.25
    elseif evName=="UNIT_SPELLCAST_START" or evName=="UNIT_SPELLCAST_CHANNEL_START" then
        if arg1=="player" then
            local endMS = nil
            if evName=="UNIT_SPELLCAST_START" and UnitCastingInfo then
                local _,_,_,_,e = UnitCastingInfo("player")
                endMS = e
            elseif UnitChannelInfo then
                local _,_,_,_,e = UnitChannelInfo("player")
                endMS = e
            end
            VF.castingUntil = endMS and (endMS / 1000 + 0.15) or (GetTime() + 1.5)
        end
    elseif evName=="UNIT_SPELLCAST_STOP" or evName=="UNIT_SPELLCAST_FAILED"
        or evName=="UNIT_SPELLCAST_INTERRUPTED" or evName=="UNIT_SPELLCAST_CHANNEL_STOP" then
        if arg1=="player" then VF.castingUntil=0 end
    else
        VF.castingUntil=0
    end
end)

local function updateSlowRows(now)
    if now < VF.nextMissionRead then return end
    if shown(LootFrame) and (GetNumLootItems() or 0)>0 then
        lootAll()
    end
    numberAt(VF.outcomes,1,8,212)
    VF.turnin=readTurnin(now)
    numberAt(VF.outcomes,9,4,VF.turnin)
    numberAt(VF.outcomes,13,8,VF.rewardSeq)
    numberAt(VF.outcomes,21,4,VF.rewardCode)
    numberAt(VF.outcomes,25,3,VF.rewardNpc)
    numberAt(VF.outcomes,28,16,VF.combatCredits)
    local code=readMission()
    local freeSlots,hasGrey,lowDur=readLogistics()
    VF.lastFreeSlots = freeSlots or 0
    local pHeal = (partyHealTarget() and availableHeal()) and true or false
    local drown = isDrowning()
    local threatMagic = 197
    if pHeal and drown then threatMagic = 200
    elseif drown then threatMagic = 199
    elseif pHeal then threatMagic = 198 end
    numberAt(VF.threat,1,8,threatMagic)
    numberAt(VF.threat,9,8,targetThreatPercent())
    numberAt(VF.mission,1,8,173)
    numberAt(VF.mission,9,4,code)
    numberAt(VF.maintenance,9,3,repairState())
    numberAt(VF.maintenance,12,2,recoveryState())
    bitAt(VF.maintenance,14,true)
    bitAt(VF.maintenance,15,UnitPowerType("player")==0 and VF.unitPowerMax("player")>0)
    bitAt(VF.maintenance,16,hasBuff("INV_Misc_Fork") or hasBuff("Drink"))
    numberAt(VF.logistics,1,8,165)
    numberAt(VF.logistics,9,5,freeSlots)
    bitAt(VF.logistics,14,hasGrey)
    bitAt(VF.logistics,15,lowDur)
    bitAt(VF.logistics,16,(freeSlots<=1 and hasGrey) or lowDur)
    local qlvl,qn,qkill = readQuestPlan()
    numberAt(VF.quest,1,8,176)
    numberAt(VF.quest,9,6,qlvl)
    numberAt(VF.quest,15,4,qn)
    bitAt(VF.quest,19,qkill)
    -- Receipt is separate from auto-attack state and from damage.
    bitAt(VF.quest,20,true)
    local orem,okey,okill,otracked,stage2 = readObjective()
    VF.scanCinderQuest(anyQuestComplete(), trackedTitle)
    local gxOut = (VF.guideX and VF.guideX > 0) and VF.guideX or (VF.autoGuideX or 0)
    local gyOut = (VF.guideY and VF.guideY > 0) and VF.guideY or (VF.autoGuideY or 0)
    numberAt(VF.guide,1,8,178)
    numberAt(VF.guide,9,12,gxOut)
    numberAt(VF.guide,21,12,gyOut)
    local _,offer,alt=alternative()
    VF.offer=offer
    numberAt(VF.strategy,1,8,183)
    numberAt(VF.strategy,9,7,alt or 0)
    numberAt(VF.objective,1,8,179)
    numberAt(VF.objective,9,6,orem)
    numberAt(VF.objective,15,7,okey)
    -- bitAt(row,offset,flag) writes cell offset+1, i.e. bit offset-1: 22 -> bit 21, 23 -> bit 22.
    bitAt(VF.objective,22,okill)
    bitAt(VF.objective,23,otracked)
    bitAt(VF.objective,24,stage2)
    -- Say the progress out loud in chat: the player (and every log reader) gets to see the same
    -- number the controller is steering by, instead of guessing why the bot walked somewhere.
    if orem ~= VF.lastObjectiveRem then
        VF.lastObjectiveRem = orem
        if otracked and DEFAULT_CHAT_FRAME then
            DEFAULT_CHAT_FRAME:AddMessage(string.format(
                "VisorField 目标：%s，还剩 %d 项%s", trackedTitle or "?", orem,
                okill and "（含击杀）" or ""))
        end
    end
    if title and title~=VF.lastMissionTitle and DEFAULT_CHAT_FRAME then
        DEFAULT_CHAT_FRAME:AddMessage("VisorField 任务："..title..(code==15 and "（未配置目标路线）" or ""))
    end
    VF.lastMissionTitle=title
    VF.nextMissionRead=now+0.3
end

local function updateExtRow(now)
    mapFix()
    local hpPct = math.floor(100*healthy("player"))
    local mpPct = math.floor(100*VF.unitPower("player")/math.max(1,VF.unitPowerMax("player")))
    VF.lastHP, VF.lastMP = hpPct, mpPct
    numberAt(VF.stats,1,7,hpPct)
    numberAt(VF.stats,8,7,mpPct)
    local _,quests=GetNumQuestLogEntries()
    numberAt(VF.stats,15,5,quests or 0)

    -- Row 3 extended v2 telemetry (36 bits)
    -- When player is a ghost, bits 6..25 carry exact corpse (cx, cy)!
    local plvl = math.min(63, math.max(0, UnitLevel("player") or 0))
    VF.lastLvl = plvl
    local isGhost = UnitIsGhost("player")
    numberAt(VF.ext,1,6,plvl)
    if isGhost then
        local cx, cy = VF.corpsePos()
        numberAt(VF.ext,7,10,math.floor((cx or 0)*1023+.5))
        numberAt(VF.ext,17,10,math.floor((cy or 0)*1023+.5))
    else
        local xpmax = math.max(1, UnitXPMax("player") or 1)
        local xppct = math.min(100, math.floor(100*(UnitXP("player") or 0)/xpmax))
        VF.lastXP = xppct
        local hasT = UnitExists("target") and not UnitIsDead("target")
        local thp = hasT and math.min(100, math.floor(100*healthy("target"))) or 0
        local tlvl = 0
        if UnitExists("target") then
            local raw = UnitLevel("target") or 0
            tlvl = raw < 0 and 63 or math.min(62, raw)
        end
        numberAt(VF.ext,7,7,xppct)
        numberAt(VF.ext,14,7,thp)
        numberAt(VF.ext,21,6,tlvl)
    end
    bitAt(VF.ext,27,UnitIsDead("player") and not isGhost)
    bitAt(VF.ext,28,isGhost)
    local tierNow, known5Now = VF.targetRangeTier()
    local meleeNow = (tierNow >= 3) or (tierNow == 2 and not known5Now)
    local autoLootOn = (VF.isModern and GetCVar and GetCVar("autoLootDefault") == "1") and 1 or 0
    numberAt(VF.maintenance,1,8,184 + tierNow * 2 + autoLootOn)
    bitAt(VF.ext,29,meleeNow)
    bitAt(VF.ext,30,tierNow >= 1)
    bitAt(VF.ext,31,now<VF.errFacingUntil)
    bitAt(VF.ext,32,now<VF.errRangeUntil)
    bitAt(VF.ext,33,now<VF.errLosUntil)
    bitAt(VF.ext,34,anyQuestComplete())
    if isGhost then
        local cx, cy = VF.corpsePos()
        bitAt(VF.ext,35,(cx or 0)>0 or (cy or 0)>0)
        bitAt(VF.ext,36,false)
    else
        bitAt(VF.ext,35,questTarget("target"))
        bitAt(VF.ext,36,suitable("target"))
    end
end

VF.corpseHasLoot = function(unit)
    if not unit then return false end
    -- Classic Era 1.14.2: CanLootUnit(guid) returns (hasLoot, canLoot).
    -- Check ONLY hasLoot (first value): a distant lootable corpse has hasLoot=true, canLoot=false,
    -- whereas an already-empty corpse has hasLoot=false so we must NOT click it!
    if VF.isModern and CanLootUnit and UnitGUID then
        local guid = UnitGUID(unit)
        if guid then
            local ok, hasLoot = pcall(CanLootUnit, guid)
            if ok and hasLoot ~= nil then
                return hasLoot and true or false
            end
        end
    end
    -- Fallback (1.12.1 or if CanLootUnit is unavailable/nil on 1.14.2): an already-empty beast
    -- corpse displays "可剥皮" / "Skinnable" in GameTooltip (corpses with loot never show skinnable).
    if GameTooltip and GameTooltip.IsShown and GameTooltip:IsShown() then
        local tipMatches = true
        if GameTooltip.GetUnit then
            local _, gUnit = GameTooltip:GetUnit()
            if gUnit and not UnitIsUnit(gUnit, unit) then
                tipMatches = false
            end
        end
        if tipMatches then
            for i = 2, 6 do
                local fs = VF.glob("GameTooltipTextLeft" .. i)
                if fs and fs.GetText then
                    local txt = fs:GetText()
                    if txt and (txt == UNIT_SKINNABLE_LEATHER or txt == UNIT_SKINNABLE_HERB
                        or txt == UNIT_SKINNABLE_ROCK or txt == UNIT_SKINNABLE_BOLTS
                        or string.find(txt, "可剥皮", 1, true)
                        or string.find(txt, "Skinnable", 1, true)) then
                        return false
                    end
                end
            end
        end
    end
    return true
end

local function updateFlagRow()
    local action,mode=context()
    VF.lastMode=mode
    local h="mouseover"
    local friendly=UnitExists(h) and not UnitIsPlayer(h) and not UnitPlayerControlled(h)
        and UnitIsFriend("player",h) and not UnitIsDead(h)
    local corpse=UnitExists(h) and UnitIsDead(h) and not UnitIsPlayer(h)
        and not UnitPlayerControlled(h) and not VF.isTappedOther(h)
    if corpse and not VF.corpseHasLoot(h) then corpse = false end
    local flags={ }
    flags[1]=not blocked()
    flags[2]=UnitAffectingCombat("player")
    flags[3]=healthy("player")<0.30
    flags[4]=healthy("player")<0.70
    flags[5]=friendly
    flags[6]=corpse
    numberAt(VF.outcomes,44,3,receiverCode("mouseover"))
    flags[7]=questTarget(h)
    flags[8]=UnitIsUnit(h,"target")
    flags[9]=suitable(h)
    flags[10]=UnitExists("target") and UnitIsDead("target")
    flags[11]=action~=nil
    flags[12]=GetCVar("autoInteract")=="1"
    flags[13]=UnitExists("targettarget") and UnitIsUnit("targettarget","player")
    flags[14]=UnitExists(h) and UnitIsUnit("mouseovertarget","player")
    flags[15]=UnitPowerType("player")==0 and VF.unitPower("player")<0.40*VF.unitPowerMax("player")
    flags[16]=VF.beat
    for i=1,8 do flags[16+i]=mode==i end
    flags[25]=shown(QuestFrame) or shown(GossipFrame) or shown(LootFrame)
    flags[26]=UnitExists("target") and UnitCanAttack("player","target")
    flags[27]=shown(TaxiFrame) or shown(TrainerFrame) or shown(ClassTrainerFrame) or shown(BankFrame) or shown(MerchantFrame)
    flags[28]=shown(SpellBookFrame) or shown(CharacterFrame) or shown(ContainerFrame1)
        or shown(GameMenuFrame) or shown(WorldMapFrame) or shown(QuestLogFrame) or shown(MovieFrame)
        or VF.chatOpen() or (shown(StaticPopup1) and StaticPopup1.which~="LOOT_BIND" and not UnitIsDeadOrGhost("player"))
    flags[29]=objectNeeded()
    -- Composite mode encoding leaves the existing physical row width unchanged.
    -- While flag 18 is set, flags 21..24 identify list, accept, progress, reward.
    if mode==2 then
        VF.lastPage=VF.dialogStage()
        VF.lastSpeaker=receiverCode("npc")
        VF.lastTitle=VF.lastPage~=1 and normalizeTitle(GetTitleText()) or ""
        flags[20+VF.lastPage]=true
    end
    if mode==9 then flags[18]=true; flags[19]=true end
    if mode==10 then flags[17]=true; flags[18]=true end
    if mode==11 then flags[17]=true; flags[19]=true end
    if mode==12 then flags[20]=true; flags[21]=true end
    if mode==13 then flags[20]=true; flags[22]=true end
    for i=1,29 do
        local v=flags[i] and 1 or 0
        VF.r0bits[i]=v
        if VF.legacyMode then VF.setColor(VF.cells[i+1],v,v,v) end
    end
end

f:SetScript("OnUpdate",function(self, dt)
    VF.elapsed=VF.elapsed+(dt or arg1 or 0)
    if VF.elapsed<0.10 then return end
    VF.elapsed=0
    VF.beat=not VF.beat
    local now=GetTime()
    if VF.isModern and not VF.inLockdown() then
        if VF.secureDirty then
            VF.refreshSecureMacros()
        elseif VF.secureBtns and VF.secureBtns[6] then
            local bSpell, bSelf = VF.scanMissingBuff(false)
            if bSpell and bSpell ~= VF.lastBuffMacroSpell then
                VF.secureBtns[6]:SetAttribute("macrotext", VF.buffMacroText(bSpell, bSelf))
                VF.lastBuffMacroSpell = bSpell
            end
        end
    end
    updateSlowRows(now)
    updateExtRow(now)
    updateFlagRow()
    -- Keep attack receipts in the same update as the selected target.
    numberAt(VF.quest,21,3,VF.strikeSeq or 0)
    bitAt(VF.quest,24,IsAttackAction(1) and IsCurrentAction(1))
    VF.sampleSeq=VF.mod(VF.sampleSeq+1,256)
    numberAt(VF.feedback,1,8,182)
    numberAt(VF.feedback,9,8,VF.sampleSeq)
    numberAt(VF.feedback,17,8,VF.targetSeq)
    numberAt(VF.feedback,25,6,VF.errorSeq)
    numberAt(VF.feedback,31,2,VF.errorKind)
    bitAt(VF.strategy,16,UnitExists("target") and VF.isTappedOther("target"))
    if not VF.stockAt or GetTime()>=VF.stockAt then
        VF.food,VF.water=countBagFood()
        VF.stockAt=GetTime()+5
    end
    numberAt(VF.strategy,17,4,math.min(15,VF.food or 0))
    numberAt(VF.strategy,21,4,math.min(15,VF.water or 0))
    numberAt(VF.strategy,25,7,math.min(127,math.floor((GetMoney() or 0)/100)))
    bitAt(VF.strategy,32,shown(TrainerFrame) or shown(ClassTrainerFrame))
    VF.flushCompactV3()
end)

-- Manual guide spot & layout switcher (/vf hud | /vf compact | /vf v3 | /vf legacy | /vf wp)
local function trim(s)
    return (string.gsub(s or "", "^%s*(.-)%s*$", "%1"))
end
SLASH_VISORFIELDWP1 = "/vf"
SlashCmdList["VISORFIELDWP"] = function(msg)
    local cmd = string.lower(trim(msg))
    if cmd == "hud" then
        VF.legacyMode = false
        VF.hudVisible = not VF.hudVisible
        VF.applyLayout()
        if DEFAULT_CHAT_FRAME then
            DEFAULT_CHAT_FRAME:AddMessage("VisorField: 迷你中文状态栏已" .. (VF.hudVisible and "开启" or "隐藏（仅保留顶边 12px 细条）"))
        end
    elseif cmd == "compact" then
        VF.legacyMode = false
        VF.hudVisible = false
        VF.applyLayout()
        if DEFAULT_CHAT_FRAME then
            DEFAULT_CHAT_FRAME:AddMessage("VisorField: 已切换极简模式（仅顶边 12px 微色带，零遮挡）")
        end
    elseif cmd == "v3" then
        VF.legacyMode = false
        VF.hudVisible = true
        VF.applyLayout()
        if DEFAULT_CHAT_FRAME then
            DEFAULT_CHAT_FRAME:AddMessage("VisorField: 已切换 v3 顶部精简条 + 迷你状态栏")
        end
    elseif cmd == "legacy" then
        VF.legacyMode = true
        VF.applyLayout()
        if DEFAULT_CHAT_FRAME then
            DEFAULT_CHAT_FRAME:AddMessage("VisorField: 已切换回旧版左上角 14 行黑白灯条")
        end
    elseif cmd == "wp" then
        local x, y = VF.playerPos()
        if not x or not y or (x <= 0 and y <= 0) then
            if DEFAULT_CHAT_FRAME then DEFAULT_CHAT_FRAME:AddMessage("VisorField: 读取地图坐标失败，请站在开阔处或打开一次世界地图再试") end
            return
        end
        VF.guideX = math.floor(x * 4095 + 0.5)
        VF.guideY = math.floor(y * 4095 + 0.5)
        if DEFAULT_CHAT_FRAME then
            DEFAULT_CHAT_FRAME:AddMessage(string.format("VisorField: 已记录目标点 %.1f, %.1f", x * 100, y * 100))
        end
    elseif cmd == "wp clear" or cmd == "clear" then
        VF.guideX, VF.guideY = 0, 0
        if DEFAULT_CHAT_FRAME then DEFAULT_CHAT_FRAME:AddMessage("VisorField: 目标点已清除") end
    elseif cmd == "wp at" then
        local x, y = VF.playerPos()
        if x and y and DEFAULT_CHAT_FRAME then
            DEFAULT_CHAT_FRAME:AddMessage(string.format("VisorField: 当前位置 %.1f, %.1f", x * 100, y * 100))
        end
    else
        if DEFAULT_CHAT_FRAME then
            DEFAULT_CHAT_FRAME:AddMessage("VisorField: /vf hud 开关状态栏 | /vf compact 极简细条 | /vf v3 精简版 | /vf legacy 旧版 | /vf wp 设任务点")
        end
    end
end
