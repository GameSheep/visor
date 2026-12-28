"""Execute the addon's shop routines against an offline copper/stock ledger."""

from pathlib import Path

ADDON = (
    Path(__file__).resolve().parents[1] / "visor/games/wow_classic/addon/VisorField/VisorField.lua"
)


def merchant(path=ADDON):
    from lupa.lua51 import LuaRuntime

    lua = LuaRuntime(unpack_returned_tuples=True)
    source = path.read_text(encoding="utf-8-sig")
    lua.compile(source)
    shop = source[
        source.index("local provisions =") : source.index("local function lootOrDialog()")
    ]
    repair = source.split("elseif cell==23 then", 1)[1].split("elseif cell==22 then", 1)[0]
    return lua.execute(
        """
local VF, MerchantFrame = {}, {}
VF.tlen=table.getn
local _heroicSpells = { A=true }
local coin, due, grey, sale, food, water, mana, costF, costW, tuition
local bought, repaired, trained, sold
function shown() return true end
function GetMoney() return coin end
function GetTime() return 100 end
function CanMerchantRepair() return true end
function GetRepairAllCost() return due, true end
function RepairAllItems()
    if due<=coin then repaired=due; coin=coin-due; due=0 end
end
function UnitPowerType() if mana then return 0 else return 1 end end
function VF.bagSlots(bag) if bag==0 then return 2+grey end return 0 end
function VF.bagLink(_,slot)
    if slot==1 then return "[Tough Jerky]" end
    if slot==2 then return "[Refreshing Spring Water]" end
    return "|cff9d9d9d[Grey]"
end
function VF.bagInfo(_,slot) if slot==1 then return true,food else return true,water end end
function VF.useBagItem(_,slot)
    assert(slot>2 and sold<grey)
    sold=sold+1; coin=coin+sale
end
function GetMerchantNumItems() return 3 end
function GetMerchantItemInfo(i)
    local name = i==2 and "Refreshing Spring Water" or "Tough Jerky"
    local price = i==2 and costW or costF
    if i==1 then price=price*2 end
    return name,nil,price,5,price>0 and -1 or 0,true
end
function BuyMerchantItem(i,n)
    local _,_,price=GetMerchantItemInfo(i)
    assert(n==1 and price>0 and price<=coin)
    coin=coin-price; bought=bought+price
    if i==2 then water=water+5 else food=food+5 end
end
function UnitAffectingCombat() return false end
function UnitIsDeadOrGhost() return false end
function GetNumTrainerServices() return 1 end
function GetTrainerServiceInfo() return "A",1,"available" end
function GetTrainerServiceCost() return tuition end
function BuyTrainerService() trained=tuition; coin=coin-trained end
"""
        + shop
        + """
return function(kind, balance, bill, items, resale, ration, drink, caster, fp, wp, skill)
    VF.trainAfter=nil
    coin,due,grey,sale,food,water,mana,costF,costW,tuition =
        balance,bill,items,resale,ration,drink,caster,fp,wp,skill
    bought,repaired,trained,sold=0,0,0,0
    if kind=="repair" then
"""
        + repair
        + """
    elseif kind=="train" then trainOne()
    else sellGreyTrash() end
    assert(coin==balance+sold*sale-bought-repaired-trained and coin>=0)
    return coin,due,grey-sold,food,water,bought,repaired,trained,sold*sale
end
"""
    )
