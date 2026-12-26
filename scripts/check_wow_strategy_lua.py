"""Run with Python and lupa.lua51. Mock only WoW client API calls, execute actual addon code."""
from pathlib import Path
from lupa.lua51 import LuaRuntime

lua=LuaRuntime()
src=(Path(__file__).resolve().parents[1]/"visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8-sig")
lua.compile(src)
lua.execute("""
SlashCmdList={}
function CreateFrame()
    local frame={}
    setmetatable(frame,{__index=function() return function() end end})
    frame.CreateTexture=function() return frame end
    return frame
end
function GetTime() return 20 end
function UnitExists() return true end
function UnitAffectingCombat() return fighting end
function UnitIsDeadOrGhost() return false end
function UnitOnTaxi() return false end
function GetNumQuestLogEntries() return 2 end
function GetQuestLogTitle(i) return titles[i],4,nil,false,nil,nil end
function GetNumQuestLeaderBoards() return 1 end
function GetQuestLogLeaderBoard() return "1/2","item",false end
function GetContainerNumSlots(b) return b==0 and 2 or 0 end
function GetContainerItemLink(_,i) return i==1 and "[Tough Jerky]" or "[Refreshing Spring Water]" end
function GetContainerItemInfo(_,i) return "tex",i==1 and stock or 1 end
function GetMoney() return money end
function UnitPowerType() return mana end
function GetMerchantNumItems() return 4 end
function GetMerchantItemInfo(i)
    return ({"Tough Jerky","Tough Hunk of Bread","Refreshing Spring Water","Other"})[i],"icon",
        ({60,20,20,1})[i],1,-1,true
end
function BuyMerchantItem(i,n) purchases=purchases..i end
function GetNumTrainerServices() return 2 end
function GetTrainerServiceInfo(i) return i==1 and "Irrelevant" or "Heroic Strike","Rank 2","available" end
function GetTrainerServiceCost() return 60 end
function BuyTrainerService(i) purchases=purchases..i end
""")
lua.execute(src+"""
titles={"血色十字军","十字军信使"}
for title,code in pairs(turninTitles) do
    local key=questKeyOf(normalizeTitle("[4] "..title))
    if routeByDelivery[code] then assert(key==routeByDelivery[code],title)
    else assert(not routeGroup[key],title) end
end
for n=1,1024 do assert(not routeGroup[questKeyOf("unknown"..n)]) end
trackedTitle,trackedIndex=titles[1],1
local i,name,key=alternative()
assert(i==2 and name==titles[2] and key==57)
VF.offer=name
fighting=true
VF.switchObjective()
assert(trackedIndex==1)
fighting=false
titles[2]="Other"
VF.switchObjective()
assert(trackedIndex==1)
titles[2]=name
VF.switchObjective()
assert(trackedIndex==2)
money,stock,purchases,mana=500,8,"",0
local food,water=countBagFood()
assert(food==8 and water==1)
restock()
assert(purchases=="3")
money,stock,purchases=119,1,""
restock()
trainOne()
assert(purchases=="")
money=500
restock()
assert(purchases=="23")
mana,purchases=1,""
restock()
assert(purchases=="2")
purchases=""
trainOne()
trainOne()
assert(purchases=="2")
function UnitLevel() return 6 end
function GetInventoryItemLink(unit,i)
    if i==16 then return "old" end
    if i==17 then return shield end
end
function GetContainerNumSlots(b) return b==0 and 1 or 0 end
function GetContainerItemLink() return "new" end
function GetItemInfo(link)
    if link=="old" then return "old",nil,1,3,"武器","剑",nil,"INVTYPE_WEAPON" end
    return "new",nil,2,4,"武器",subtype,nil,location
end
function UseContainerItem() equipped=true end
shield,subtype,location="shield","剑","INVTYPE_2HWEAPON"
assert(not autoEquipUpgrade() and not equipped)
shield,subtype,location=nil,"斧","INVTYPE_WEAPON"
assert(not autoEquipUpgrade() and not equipped)
function GetNumSkillLines() return 2 end
function GetSkillLineInfo(i)
    if i==1 then return "剑",false,nil,20 end
    return "斧",false,nil,axeSkill
end
axeSkill=2
assert(not autoEquipUpgrade() and not equipped)
axeSkill=22
assert(autoEquipUpgrade() and equipped)
equipped=false
subtype="剑"
assert(autoEquipUpgrade() and equipped)
function UnitIsTapped() return true end
function UnitIsTappedByPlayer() return false end
smartCombatStrike(false)
""")
print("Lua strategy, objective receipt guards, stock, restock, trainer, equip and tap guards OK")
