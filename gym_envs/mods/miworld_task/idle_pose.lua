-- Ordinary idle is a neutral pose, not the character mesh's breathing loop.
-- Head_Control/Body_Control still provide live look direction independently.
local M = {}
function M.apply(models)
    local changed = 0
    for _, name in ipairs({'mcl_armor_character.b3d', 'mcl_armor_character_female.b3d'}) do
        local model = models[name]
        if model and model.animations and model.animations.stand then
            model.animations.stand = {x=1, y=1}
            changed = changed + 1
        end
    end
    return changed
end
function M.install()
    minetest.register_on_mods_loaded(function()
        local count = M.apply(mcl_player and mcl_player.registered_player_models or {})
        minetest.log('action', '[miworld_task] neutral idle enabled for '..count..' player models')
    end)
end
return M
