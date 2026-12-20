-- Candidate work poses are checked against real geometry and ray hits.
-- This module only reads the world; moving/placing remains player-controlled.
local M = {}

function M.find(api, target, operation, base_y, ray, built)
    local poses = {}
    local dirs = {{0,-1,0},{-1,0,0},{1,0,0},{0,0,-1},{0,0,1},{0,1,0}}
    local function node(p) return api.registered_nodes[api.get_node(p).name] or {} end
    local function open(p)
        local d = node(p)
        return d.walkable == false and (not d.liquidtype or d.liquidtype == 'none')
    end
    local function equal(a,b) return a and b and a.x==b.x and a.y==b.y and a.z==b.z end
    local function add(a,b,k) return {x=a.x+b[1]*k,y=a.y+b[2]*k,z=a.z+b[3]*k} end
    for dx=-3,3 do for dz=-3,3 do
        local radius2 = dx*dx+dz*dz
        -- A pose in an immediately adjacent/diagonal column can be reached
        -- while the player's collision box still overlaps the target node.
        -- The click then looks valid but the engine rejects it as
        -- ``player_collision`` forever.  Keep at least two horizontal nodes
        -- between pose centre and target; all candidates remain within reach.
        if radius2>=4 and radius2<=13 then
            for y=math.max(base_y-1, target.y-6),math.max(base_y+3, target.y+1) do
                local ground={x=target.x+dx,y=y,z=target.z+dz}
                local name=api.get_node(ground).name
                local d=node(ground)
                if d.walkable and not d.buildable_to
                    and (not d.liquidtype or d.liquidtype=='none')
                    and api.get_item_group(name,'leaves')==0
                    and (api.get_item_group(name,'tree')==0 or built(ground))
                    and open(add(ground,{0,1,0},1)) and open(add(ground,{0,1,0},2)) then
                    local eye={x=ground.x,y=y+2.1,z=ground.z}
                    for _,dir in ipairs(dirs) do
                        local support=operation=='dig' and target or add(target,dir,1)
                        local sd=node(support)
                        if operation=='dig' or sd.walkable and not sd.buildable_to then
                            local aim=add(support,dir,operation=='dig' and .495 or -.49)
                            local distance2=(eye.x-aim.x)^2+(eye.y-aim.y)^2+(eye.z-aim.z)^2
                            if distance2<=4.1^2 then
                                local hit=ray(eye,aim)
                                if hit and equal(hit.under,support)
                                    and (operation=='dig' or equal(hit.above,target)) then
                                    poses[#poses+1]={x=ground.x,y=y+.5,z=ground.z}
                                    break
                                end
                            end
                        end
                    end
                end
            end
        end
    end end
    return poses
end
return M
