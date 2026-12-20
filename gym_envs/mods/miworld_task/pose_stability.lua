-- Filter visual body heading only; never modify player aim, velocity or position.
local M = {}
local pi = math.pi
function M.wrap(a) return (a + pi) % (2*pi) - pi end
function M.update(s, yaw, vx, vz, dt, velocity_yaw)
    dt = math.max(0, math.min(dt, .2))
    local speed = math.sqrt(vx*vx + vz*vz)
    if not s.body then s.body = yaw end
    if speed < .15 then s.moving=false; s.move_time=0
    elseif speed > .3 then
        s.move_time=(s.move_time or 0)+dt
        if s.move_time >= .15 then s.moving=true end
    else s.move_time=0 end
    local desired = s.body
    if s.moving then
        desired = yaw + math.max(-.7, math.min(.7, M.wrap(velocity_yaw-yaw)))
    else
        local delta = M.wrap(yaw-s.body)
        if math.abs(delta) > .7 then desired=yaw-(delta>0 and .7 or -.7) end
    end
    local error=M.wrap(desired-s.body)
    local change=math.max(-2.1*dt,math.min(2.1*dt,error))
    if math.abs(error) > .005 then s.body=M.wrap(s.body+change) end
    s.offset=M.wrap(s.body-yaw)
    s.speed=speed
    return s.offset
end
function M.install()
    local states={}
    local epoch,dt=0,.05
    minetest.register_globalstep(function(delta) epoch=epoch+1;dt=delta end)
    minetest.register_on_leaveplayer(function(p) states[p:get_player_name()]=nil end)
    minetest.register_on_mods_loaded(function()
        if not mcl_util or not mcl_util.set_bone_position then return end
        local original=mcl_util.set_bone_position
        mcl_util.set_bone_position=function(player,bone,pos,rot,scale)
            if rot and (bone=="Head_Control" or bone=="Body_Control") and player:is_player() then
                local name=player:get_player_name()
                local props=player:get_properties()
                local flying=mcl_playerplus and mcl_playerplus.elytra[player]
                local normal=not player:get_attach() and not player:get_player_control().sneak
                    and player:get_hp()>0 and math.abs((props.eye_height or 1.6)-1.6)<.01
                    and not (flying and flying.active)
                if normal and math.abs(rot.z)<.001 and (bone~="Body_Control" or math.abs(rot.x)<.001) then
                    local s=states[name] or {};states[name]=s
                    if s.epoch~=epoch then
                        local v=player:get_velocity()
                        M.update(s,player:get_look_horizontal(),v.x,v.z,dt,minetest.dir_to_yaw(v))
                        s.epoch=epoch
                    end
                    rot={x=rot.x,y=bone=="Head_Control" and s.offset or -s.offset,z=rot.z}
                else states[name]=nil end
            end
            return original(player,bone,pos,rot,scale)
        end
    end)
    function M.snapshot(player)
        local s=states[player:get_player_name()]
        if s then return {body_yaw=s.body,relative_yaw=s.offset,speed=s.speed,moving=s.moving or false,
            animation_range=player.get_animation and player:get_animation() or nil} end
    end
end
return M
