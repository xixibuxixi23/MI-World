-- Read-only terrain assessment. No artificial pad and no tree/canopy fallback.
local M = {}

function M.material_matches(expected, actual)
    return expected == actual or expected == 'mcl_core:dirt' and
        (actual == 'mcl_core:dirt_with_grass' or actual == 'mcl_core:dirt_with_grass_snow')
end

function M.can_support(api, pos)
    local name = api.get_node(pos).name
    local def = api.registered_nodes[name]
    return name ~= "ignore" and def and def.walkable and not def.buildable_to
        and (not def.liquidtype or def.liquidtype == "none")
end

local STRAIGHT_DIRECTIONS = {
    {x=0,z=1,yaw=0}, {x=1,z=0,yaw=math.pi/2},
    {x=0,z=-1,yaw=math.pi}, {x=-1,z=0,yaw=-math.pi/2},
}

function M.straight_line_layout(base, actor_count, seed)
    -- Keep this activity independent of the backing task footprint. The
    -- walker starts four nodes before the observer and continues seven nodes
    -- beyond it along one seed-selected cardinal lane.
    local direction = STRAIGHT_DIRECTIONS[(seed % #STRAIGHT_DIRECTIONS) + 1]
    local right = {x=direction.z,z=-direction.x}
    local walker = seed % actor_count
    local observer = (walker + 1) % actor_count
    local records, spectator = {}, 0
    for actor = 0, actor_count - 1 do
        local along, lateral = 0, 0
        if actor == walker then
            along = -4
        elseif actor ~= observer then
            spectator = spectator + 1
            lateral = spectator % 2 == 1 and 2 or -2
        end
        records[#records + 1] = {
            actor=actor,
            x=base.x + direction.x * along + right.x * lateral,
            z=base.z + direction.z * along + right.z * lateral,
            yaw=actor == walker and direction.yaw or direction.yaw + math.pi,
            side=seed % #STRAIGHT_DIRECTIONS, lateral_offset=lateral,
            clearance=math.abs(along),
        }
    end
    return records, direction
end

function M.assess_straight_line(api, base, actor_count, seed)
    local records, direction = M.straight_line_layout(base, actor_count, seed)
    local function solid_ground(p)
        local name = api.get_node(p).name
        local def = api.registered_nodes[name]
        return name ~= "ignore" and def and def.walkable and not def.buildable_to
            and api.get_item_group(name, "leaves") == 0
            and api.get_item_group(name, "tree") == 0
            and (not def.liquidtype or def.liquidtype == "none")
    end
    local function open_for_walking(p)
        local name = api.get_node(p).name
        local def = api.registered_nodes[name]
        return name == "air" or def and def.buildable_to
            and (not def.liquidtype or def.liquidtype == "none")
    end
    local function surface(x, z)
        for dy = 4, -4, -1 do
            local y = base.y + dy
            if solid_ground({x=x,y=y,z=z})
                    and open_for_walking({x=x,y=y+1,z=z})
                    and open_for_walking({x=x,y=y+2,z=z}) then
                return y
            end
        end
    end
    local heights, low, high, previous = {}, nil, nil, nil
    local function inspect(x, z)
        local key = x .. "," .. z
        if heights[key] ~= nil then return true end
        local y = surface(x, z)
        if not y then return false end
        if api.get_natural_light and
                (api.get_natural_light({x=x,y=y+2,z=z}, .5) or 0) < 8 then
            return false
        end
        heights[key] = y
        low, high = math.min(low or y, y), math.max(high or y, y)
        return true
    end
    -- These are the exact lane limits used by SocialMovementProtocol: walker
    -- at -4, observer at 0, and the final pass target at +7.
    for along = -4, 7 do
        local x = base.x + direction.x * along
        local z = base.z + direction.z * along
        if not inspect(x, z) then return nil end
        local y = heights[x .. "," .. z]
        if previous and math.abs(y - previous) > 1 then return nil end
        previous = y
    end
    -- The Python navigator gives an untyped semantic goal one node of vertical
    -- tolerance. Keep the whole lane within that range of the walker's start.
    if high - low > 1 then return nil end
    local spawn_positions = {}
    for _, record in ipairs(records) do
        if not inspect(record.x, record.z) then return nil end
        local y = heights[record.x .. "," .. record.z]
        spawn_positions[#spawn_positions + 1] = {
            x=record.x, y=y+.55, z=record.z, actor=record.actor,
        }
    end
    return {clear={}, spawn_positions=spawn_positions}
end

function M.assess(api, base, bounds, spawns, max_clear, footprint)
    -- Surface construction needs natural daylight, not merely a standable
    -- cave floor. Noon sampling is independent of the current clock.
    if api.get_natural_light and (api.get_natural_light(
            {x=base.x,y=base.y+2,z=base.z}, .5) or 0) < 8 then return nil end
    local cells, clear, seen = {}, {}, {}
    local function key(p) return p.x .. "," .. p.y .. "," .. p.z end
    local function solid_ground(p)
        local name = api.get_node(p).name
        local def = api.registered_nodes[name]
        return def and def.walkable and not def.buildable_to
            and name ~= "ignore" and api.get_item_group(name, "leaves") == 0
            and api.get_item_group(name, "tree") == 0
            and (not def.liquidtype or def.liquidtype == "none")
    end
    local function inspect(p, must_be_air)
        local name = api.get_node(p).name
        if name == "air" then return true end
        local def = api.registered_nodes[name]
        if not def or name == "ignore" or def.diggable == false
                or (def.liquidtype and def.liquidtype ~= "none")
                or api.get_item_group(name, "leaves") > 0
                or api.get_item_group(name, "tree") > 0 then return false end
        if must_be_air then return false end
        -- Only small surface irregularities/decorations; never cut a hillside.
        if not def.buildable_to and (p.y > base.y + 1 or not (
                api.get_item_group(name, "soil") > 0
                or api.get_item_group(name, "sand") > 0
                or api.get_item_group(name, "stone") > 0)) then return false end
        if not seen[key(p)] then
            seen[key(p)] = true
            clear[#clear + 1] = {x = p.x, y = p.y, z = p.z, node = name}
        end
        return #clear <= max_clear
    end
    local spawn_positions = {}
    local function open_for_walking(p)
        local name = api.get_node(p).name
        local def = api.registered_nodes[name]
        return name == "air" or def and def.buildable_to
            and (not def.liquidtype or def.liquidtype == "none")
    end
    local function surface(x,z)
        for dy = 1,-1,-1 do
            local y = base.y + dy
            if solid_ground({x=x,y=y,z=z}) and solid_ground({x=x,y=y-1,z=z})
                    and open_for_walking({x=x,y=y+1,z=z})
                    and open_for_walking({x=x,y=y+2,z=z}) then return y end
        end
    end
    local required = nil
    if footprint then
        required = {}
        for _, o in ipairs(footprint) do required[o[1] .. "," .. o[3]] = true end
    end
    local walk = {}
    local function horizontal_key(x,z) return x .. "," .. z end
    local min_x,max_x,min_z,max_z = base.x+bounds[1]-2,base.x+bounds[2]+2,
        base.z+bounds[3]-2,base.z+bounds[4]+2
    for _, spawn in ipairs(spawns) do
        min_x=math.min(min_x,math.floor(spawn.x+.5)-1)
        max_x=math.max(max_x,math.floor(spawn.x+.5)+1)
        min_z=math.min(min_z,math.floor(spawn.z+.5)-1)
        max_z=math.max(max_z,math.floor(spawn.z+.5)+1)
    end
    for x = min_x, max_x do
        for z = min_z, max_z do
            local inside = x >= base.x+bounds[1] and x <= base.x+bounds[2]
                and z >= base.z+bounds[3] and z <= base.z+bounds[4]
            if required then inside = required[horizontal_key(x-base.x,z-base.z)] == true end
            if inside then
                if not solid_ground({x=x,y=base.y,z=z})
                        or not solid_ground({x=x,y=base.y-1,z=z}) then return nil end
                for y = base.y + 1, base.y + (bounds[5] or 2) do
                    if not inspect({x=x,y=y,z=z}, false) then return nil end
                end
            else
                local y = surface(x,z)
                if y then walk[horizontal_key(x,z)] = {x=x,y=y,z=z} end
            end
        end
    end
    for i, spawn in ipairs(spawns) do
        local x,z = math.floor(spawn.x+.5),math.floor(spawn.z+.5)
        local y = surface(x,z)
        if not y then return nil end
        if api.get_natural_light and (api.get_natural_light({x=x,y=y+2,z=z}, .5) or 0)<8 then return nil end
        walk[horizontal_key(x,z)] = {x=x,y=y,z=z}
        spawn_positions[i] = {x=spawn.x,y=y+.55,z=spawn.z,actor=spawn.actor}
    end
    -- A connected usable route is sufficient; an isolated tree or uneven
    -- corner outside the footprint need not invalidate the entire worksite.
    if #spawn_positions > 0 then
        local first = spawn_positions[1]
        local queue = {walk[horizontal_key(math.floor(first.x+.5),math.floor(first.z+.5))]}
        local reached, head = {}, 1
        reached[horizontal_key(queue[1].x,queue[1].z)] = true
        while head <= #queue do
            local cell = queue[head]; head = head + 1
            for _, d in ipairs({{1,0},{-1,0},{0,1},{0,-1}}) do
                local k = horizontal_key(cell.x+d[1],cell.z+d[2])
                local next_cell = walk[k]
                if next_cell and not reached[k] and math.abs(next_cell.y-cell.y)<=1 then
                    reached[k] = true; queue[#queue+1] = next_cell
                end
            end
        end
        for _, spawn in ipairs(spawn_positions) do
            if not reached[horizontal_key(math.floor(spawn.x+.5),math.floor(spawn.z+.5))] then return nil end
        end
        local sides = {}
        for _, cell in ipairs(queue) do
            if cell.x < base.x+bounds[1] then sides.left=true end
            if cell.x > base.x+bounds[2] then sides.right=true end
            if cell.z < base.z+bounds[3] then sides.front=true end
            if cell.z > base.z+bounds[4] then sides.back=true end
        end
        if not (sides.left and sides.right and sides.front and sides.back) then return nil end
    end
    table.sort(clear, function(a,b)
        if a.y ~= b.y then return a.y > b.y end
        if a.x ~= b.x then return a.x < b.x end
        return a.z < b.z
    end)
    return {clear = clear, spawn_positions=spawn_positions}
end
return M
