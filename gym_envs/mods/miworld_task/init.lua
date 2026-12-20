local encoded = minetest.settings:get("miworld_task_spec") or ""
local decoded = minetest.decode_base64(encoded)
local task = decoded and minetest.parse_json(decoded) or nil
if type(task) ~= "table" then
	minetest.log("error", "[miworld_task] missing miworld_task_spec")
	return
end

-- Solaris disables generated structures for structureEval so pre-existing
-- houses cannot be mistaken for the structure produced during the episode.
-- VoxeLibre's villages are a dedicated mapgen generator rather than part of
-- mcl_disabled_structures, so remove that generator explicitly for this branch.
if task.eval_natural_structures == false and mcl_mapgen_core
		and mcl_mapgen_core.unregister_generator then
	mcl_mapgen_core.unregister_generator("villages")
	minetest.log("action", "[miworld_task] disabled natural village generation")
end

-- Dataset-only melee tools keep the familiar iron weapon appearance while
-- avoiding the 6/9 damage of normal iron equipment in multi-hostile scenes.
-- Register separate items so ordinary player weapons retain game balance.
minetest.register_tool("miworld_task:npc_sword", {
	description = "NPC Sword",
	inventory_image = "default_tool_steelsword.png",
	wield_image = "default_tool_steelsword.png",
	range = 3,
	groups = {weapon = 1, sword = 1, not_in_creative_inventory = 1},
	tool_capabilities = {
		full_punch_interval = 0.625,
		damage_groups = {fleshy = 2},
	},
	_mcl_toollike_wield = true,
})

minetest.register_tool("miworld_task:npc_axe", {
	description = "NPC Axe",
	inventory_image = "default_tool_steelaxe.png",
	wield_image = "default_tool_steelaxe.png",
	range = 3,
	groups = {tool = 1, axe = 1, not_in_creative_inventory = 1},
	tool_capabilities = {
		full_punch_interval = 1.11111111,
		damage_groups = {fleshy = 3},
	},
	_mcl_toollike_wield = true,
})

local site_selection = dofile(minetest.get_modpath("miworld_task") .. "/site_selection.lua")
local work_positions = dofile(minetest.get_modpath("miworld_task") .. "/work_positions.lua")
local solaris_village = dofile(minetest.get_modpath("miworld_task") .. "/solaris_village.lua")
local pose_stability = dofile(minetest.get_modpath("miworld_task") .. "/pose_stability.lua")
pose_stability.install()
local idle_pose = dofile(minetest.get_modpath("miworld_task") .. "/idle_pose.lua")
idle_pose.install()
local navigation_passable_ids = {126}
local navigation_support_ids = {}
local iron_shovel_diggable_ids = {}
local iron_shovel_diggable_id_set = {}
local state_path = minetest.get_worldpath() .. "/miworld_state.json"
local combat_ready_path = minetest.get_worldpath() .. "/miworld_combat_ready"
local origin = nil
local targets = {}
local events = {}
local elapsed = 0
local server_tick = 0
local event_tick = -1
local within_tick_order = 0
local initialized = false
local completed = false
local site_search_active = false
local site_search_attempt = 0
local selected_site_plan = nil
local native_mob_objects = {}
local native_mobs_started = false
local last_target_progress = 0
local active_component = 1
local last_write = -1
local last_sanitize = -1
local arena_minp = nil
local arena_maxp = nil
local protected = {}
local target_cells = {}
local target_material_by_key = {}
local placed_target_cells = {}
local initial_cells = {}
local scaffold_cells = {}
local death_hud_flags = {}
local death_visible_hudbars = {}
local death_overlay_ids = {}
local restore_death_hud
local scaffold_material = ((task.temporary_scaffold or {}).material) or "mcl_core:dirt"
local cooperative = task.builder_mode == "cooperative_teacher"
local scenario_mode = task.builder_mode == "scenario"
local controlled_multiplayer = cooperative or scenario_mode
-- Hunger remains enabled for the normal HUD and movement rules, but dataset
-- scenarios do not model eating, saturation, or the hidden regeneration timer.
-- Suppress positive HP changes so HP transitions remain attributable to the
-- recorded damage process. Explicit initialization restores use the guarded
-- helper below.
local allow_scenario_hp_increase = false
local function restore_scenario_hp(player, hp)
	allow_scenario_hp_increase = true
	player:set_hp(hp)
	allow_scenario_hp_increase = false
end
local function respawn_scenario_player(player)
	allow_scenario_hp_increase = true
	player:respawn()
	allow_scenario_hp_increase = false
end
minetest.register_on_player_hpchange(function(_, hp_change)
	if scenario_mode and hp_change > 0 and not allow_scenario_hp_increase then
		return 0
	end
	return hp_change
end, true)
local agent_count = tonumber(minetest.settings:get("craftium_num_agents")) or 2
local scenario_seed = math.floor(math.abs(tonumber(task.scenario_seed) or 0))
local social_movement_episode = {
	voxel_explore = true,
	straight_line_walk = true,
	chase = true,
	orbit = true,
	walk_look = true,
	walk_look_away = true,
}
local cooperation = task.cooperation or {}
local cooperation_mode = cooperation.mode or "fixed_front_back"
local pipeline_dig_fill = cooperation_mode == "coupled_dig_fill" and cooperation.pipeline == true
local palette = {
	"mcl_tools:pick_iron",
	"mcl_core:cobble",
	"mcl_core:wood",
	"mcl_core:tree",
	"mcl_core:glass",
	"mcl_core:brick_block",
	"mcl_core:stonebrick",
	"mcl_core:dirt",
	"mcl_ocean:sea_lantern",
}
local material_slots = {}
for slot, material in ipairs(palette) do material_slots[material] = slot end
local voxel_radius = {
	x = tonumber(minetest.settings:get("voxel_obs_rx")) or 24,
	y = tonumber(minetest.settings:get("voxel_obs_ry")) or 24,
	z = tonumber(minetest.settings:get("voxel_obs_rz")) or 24,
}

local function pos_record(pos)
	return {x = math.floor(pos.x + 0.5), y = math.floor(pos.y + 0.5), z = math.floor(pos.z + 0.5)}
end

local function same_pos(a, b)
	return a and b and a.x == b.x and a.y == b.y and a.z == b.z
end

local function pos_key(pos)
	return string.format("%d,%d,%d", pos.x, pos.y, pos.z)
end

local function scaffold_foot_pos(player)
	local pos = player:get_pos()
	return {x = math.floor(pos.x + 0.5), y = math.floor(pos.y + 0.5), z = math.floor(pos.z + 0.5)}
end

local function scaffold_records()
	local records = {}
	for key, actor in pairs(scaffold_cells) do
		local x, y, z = key:match("^(-?%d+),(-?%d+),(-?%d+)$")
		if x and y and z then
			table.insert(records, {x = tonumber(x), y = tonumber(y), z = tonumber(z), actor = actor})
		end
	end
	table.sort(records, function(a, b)
		if a.y ~= b.y then return a.y < b.y end
		if a.z ~= b.z then return a.z < b.z end
		return a.x < b.x
	end)
	return records
end

local function eye_position(player)
	local pos = player:get_pos()
	local properties = player:get_properties() or {}
	pos.y = pos.y + (tonumber(properties.eye_height) or 1.625)
	return pos
end

local function first_node_on_ray(origin_pos, destination)
	for pointed in minetest.raycast(origin_pos, destination, false, false) do
		if pointed.type == "node" then
			local node = minetest.get_node_or_nil(pointed.under)
			return {under = pos_record(pointed.under), above = pos_record(pointed.above),
				name = node and node.name or "ignore"}
		end
	end
	return nil
end

local function add_event(kind, extra)
	if event_tick ~= server_tick then
		event_tick = server_tick
		within_tick_order = 0
	end
	local value = {event = kind, elapsed = elapsed, task_id = task.task_id,
		task_text = task.task_text, server_tick = server_tick,
		within_tick_order = within_tick_order}
	within_tick_order = within_tick_order + 1
	for key, item in pairs(extra or {}) do value[key] = item end
	table.insert(events, value)
end

local function make_targets(base)
	for component_index, component in ipairs(task.components or {}) do
		local min_x = nil
		local max_x = nil
		local min_z = nil
		local max_z = nil
		for _, component_offset in ipairs(component.target_offsets or {}) do
			local offset_x = component_offset[1]
			local offset_z = component_offset[3]
			min_x = not min_x and offset_x or math.min(min_x, offset_x)
			max_x = not max_x and offset_x or math.max(max_x, offset_x)
			min_z = not min_z and offset_z or math.min(min_z, offset_z)
			max_z = not max_z and offset_z or math.max(max_z, offset_z)
		end
		local midpoint_x = ((min_x or 0) + (max_x or 0)) / 2
		local midpoint_z = ((min_z or 0) + (max_z or 0)) / 2
		for offset_index, offset in ipairs(component.target_offsets or {}) do
			local target = {x = base.x + offset[1], y = base.y + offset[2], z = base.z + offset[3]}
			local key = pos_key(target)
			local operation = component.operation or task.operation
			local material = nil
			if type(component.target_materials) == "table" then material = component.target_materials[offset_index] end
			material = material or component.material or task.material or "mcl_core:stonebrick"
			protected[key] = true
			if not target_cells[key] then
				target_cells[key] = true
				if operation == "dig" then
					local existing = minetest.get_node(target)
					local definition = minetest.registered_nodes[existing.name]
					local preserve_natural = task.dig_source_policy == "preserve_natural"
						and existing.name ~= "ignore" and definition
						and definition.walkable == true and definition.buildable_to ~= true
					if not preserve_natural and not component.site_preparation then
						minetest.set_node(target, {name = task.source_material or "mcl_core:stone"})
					end
				else
					minetest.set_node(target, {name = "air"})
				end
			end
			if operation == "place" then target_material_by_key[key] = material end
			local assigned_actor = "agent0"
			local target_order = offset_index
			if cooperative then
					if cooperation_mode == "coupled_dig_fill" then
						assigned_actor = operation == "dig" and "agent0" or "agent1"
					elseif cooperation_mode == "fixed_layers" then
						assigned_actor = math.abs(offset[2]) % 2 == 1 and "agent0" or "agent1"
					elseif cooperation_mode == "fixed_left_right" then
					if offset[1] > midpoint_x then
						assigned_actor = "agent1"
					elseif offset[1] == midpoint_x and component_index % 2 == 0 then
						assigned_actor = "agent1"
					end
					target_order = math.floor(math.abs(offset[1] - midpoint_x) * 100) + offset_index
				else
					if offset[3] > midpoint_z then
						assigned_actor = "agent1"
					elseif offset[3] == midpoint_z then
						if offset[2] > 1 then
							assigned_actor = component_index % 2 == 1 and "agent1" or "agent0"
						elseif offset[1] > midpoint_x then
							assigned_actor = "agent1"
						elseif offset[1] == midpoint_x and component_index % 2 == 0 then
							assigned_actor = "agent1"
						end
					end
					target_order = math.floor(math.abs(offset[3] - midpoint_z) * 100) + offset_index
					end
			end
			if scenario_mode and type(component.target_actors) == "table"
					and component.target_actors[offset_index] then
				assigned_actor = tostring(component.target_actors[offset_index])
			end
			table.insert(targets, {target = target, component_index = component_index,
				target_order = target_order, operation = operation, material = material,
				assigned_actor = assigned_actor, completed = false})
		end
	end
end

local function material_slot(material)
	if not material then return nil end
	return material_slots[material] or material_slots[task.material] or 1
end

local function apply_initial_nodes(base)
	for _, record in ipairs(task.initial_nodes or {}) do
		local offset = record.offset
		local pos = {x = base.x + offset[1], y = base.y + offset[2], z = base.z + offset[3]}
		local key = pos_key(pos)
		protected[key] = true
		initial_cells[key] = record.node
		minetest.set_node(pos, {name = record.node})
	end
end

local function sanitize_arena()
	if not arena_minp or not arena_maxp then return end
	local function sanitize_cell(pos, fallback)
		local key = pos_key(pos)
		local name = minetest.get_node(pos).name
		if target_cells[key] then
			if task.operation == "mixed" then return end
			if task.operation == "place" then
				local material = target_material_by_key[key] or task.material
				if placed_target_cells[key] then
					if name ~= material then minetest.set_node(pos, {name = material}) end
				elseif name ~= "air" then
					minetest.set_node(pos, {name = "air"})
				end
			else
				local source = task.source_material or "mcl_core:stone"
				if name ~= "air" and name ~= source then minetest.set_node(pos, {name = source}) end
			end
		elseif initial_cells[key] then
			if name ~= initial_cells[key] then minetest.set_node(pos, {name = initial_cells[key]}) end
		elseif scaffold_cells[key] then
			if name == "air" then scaffold_cells[key] = nil; protected[key] = nil end
		elseif not protected[key] and name ~= fallback then
			minetest.set_node(pos, {name = fallback})
		end
	end
	for x = arena_minp.x, arena_maxp.x do
		for z = arena_minp.z, arena_maxp.z do
			for _, y in ipairs({origin.y - 1, origin.y}) do
				local base_pos = {x = x, y = y, z = z}
				sanitize_cell(base_pos, "mcl_core:stone")
			end
			for y = origin.y + 1, arena_maxp.y do
				local pos = {x = x, y = y, z = z}
				sanitize_cell(pos, "air")
			end
		end
	end
end

local function target_done(record)
	if record.operation == "dig" then return record.completed end
	if task.operation == "mixed" then return record.completed end
	local name = minetest.get_node(record.target).name
	if task.operation == "dig" then return name == "air" end
	local key = pos_key(record.target)
	local expected = target_material_by_key[key] or task.material
	if not placed_target_cells[key] or not site_selection.material_matches(expected,name) then return false end
	local previous = record.observed_material or expected
	if name ~= previous then
		-- Natural grass growth preserves the dirt block's construction role.
		-- Observe and log it, without rewriting the world or attributing an edit
		-- to a player who did not perform one.
		add_event("block_natural_update", {position=pos_record(record.target),
			old_node=previous,new_node=name,reason="dirt_surface_growth"})
	end
	record.observed_material = name
	return true
end

local function effective_actor(record)
	return record.assigned_actor
end

local function actor_may_work(record, actor)
	if not controlled_multiplayer or effective_actor(record) == actor then return true end
	if not scenario_mode or (task.agent_roles or {})[actor] ~= "builder" then return false end
	-- Preserve the planned spatial split while both builders have work. Once a
	-- builder has completed its part of the active stage, let it assist with the
	-- remaining owner's targets. This prevents one unreachable final block from
	-- parking the whole episode and records the actual helper as event actor.
	for _, candidate in ipairs(targets) do
		if (candidate.component_index == active_component or pipeline_dig_fill)
				and not target_done(candidate) and effective_actor(candidate) == actor then
			return false
		end
	end
	return elapsed - last_target_progress >= 6.0
end

local function component_done(index)
	for _, record in ipairs(targets) do
		if record.component_index == index and not target_done(record) then return false end
	end
	return true
end

local function component_record(index)
	local component = (task.components or {})[index]
	if not component then return nil end
	local material = component.material or task.material
	return {component_id = component.component_id, component_text = component.component_text,
		component_index = index, component_count = #(task.components or {}),
		material = material, material_slot = material_slot(material),
		operation = component.operation or task.operation}
end

local function pipeline_counts()
	local dug = 0
	local filled = 0
	local remaining_digs = 0
	for _, record in ipairs(targets) do
		if record.operation == "dig" then
			if record.completed then dug = dug + 1 else remaining_digs = remaining_digs + 1 end
		elseif record.operation == "place" and record.completed then
			filled = filled + 1
		end
	end
	return dug, filled, remaining_digs
end

local function matching_dig_completed(record)
	for _, candidate in ipairs(targets) do
		if candidate.operation == "dig" and candidate.completed
				and same_pos(pos_record(candidate.target), pos_record(record.target)) then
			return true
		end
	end
	return false
end

local function pipeline_record_ready(record)
	if not pipeline_dig_fill or record.operation == "dig" then return true end
	if not matching_dig_completed(record) then return false end
	local dug, filled, remaining_digs = pipeline_counts()
	local gap = tonumber(cooperation.pipeline_gap) or 2
	return remaining_digs == 0 or dug - filled >= gap
end

local function equip_player(player)
	local inv = player:get_inventory()
	inv:set_list("main", {})
	local name = player:get_player_name()
	local weapon = type(task.agent_weapons) == "table" and task.agent_weapons[name] or nil
	if type(weapon) == "table" and type(weapon.weapon_item) == "string" then
		inv:set_stack("main", 1, ItemStack(weapon.weapon_item))
		player:set_wielded_item(ItemStack(weapon.weapon_item))
		return
	end
	for slot, item_name in ipairs(palette) do
		if slot == 1 and ((task.agent_roles or {})[name] == "roamer"
			or task.episode_type == "mine_together") then
			item_name = "mcl_tools:shovel_iron"
		end
		local count = slot == 1 and 1 or 99
		inv:set_stack("main", slot, ItemStack(item_name .. " " .. count))
	end
end

local function task_horizontal_bounds()
	local min_x, max_x, min_z, max_z = 0, 0, 0, 0
	local function include(offset)
		if type(offset) ~= "table" then return end
		min_x, max_x = math.min(min_x, offset[1]), math.max(max_x, offset[1])
		min_z, max_z = math.min(min_z, offset[3]), math.max(max_z, offset[3])
	end
	for _, component in ipairs(task.components or {}) do
		if not component.site_preparation then
			for _, offset in ipairs(component.target_offsets or {}) do include(offset) end
		end
	end
	for _, node in ipairs(task.initial_nodes or {}) do include(node.offset) end
	return min_x, max_x, min_z, max_z
end

local function task_has_requirement(value)
	for _, requirement in ipairs(task.requirements or {}) do
		if requirement == value then return true end
	end
	return false
end

local function scenario_spawn(index, base, _spawn_distance)
	-- Put players around the actual task footprint instead of around one fixed
	-- origin cell. The seed changes side assignment, direction and a small
	-- tangential offset. In mixed builder scenes, non-builders start beyond the
	-- local construction terrace so that four-player episodes do not begin with
	-- roamers physically blocking the teachers.
	if task.eval_benchmark == "solaris_compatible_v1" then
		-- Solaris uses task-specific initial distance ranges in either world type:
		-- structure is fixed at six nodes, most controls use 10--12, and the two
		-- turn-to-look controls inherit the default 10--15. The Python plan stores
		-- one deterministic distance from that range for this episode.
		local axis = scenario_seed % 2
		local swap = math.floor(scenario_seed / 2) % 2
		local distance = tonumber((task.eval_condition or {}).initial_actor_distance) or 10
		local negative_offset = -math.floor(distance / 2)
		local positive_offset = negative_offset + distance
		local side = index == 0 and negative_offset or positive_offset
		if swap == 1 then
			side = index == 0 and positive_offset or negative_offset
		end
		local dx = axis == 0 and side or 0
		local dz = axis == 1 and side or 0
		return {x=base.x+dx,y=base.y+1,z=base.z+dz},
			minetest.dir_to_yaw({x=-dx, y=0, z=-dz}),
			{side=index, lateral_offset=0, clearance=math.max(math.abs(side), 3),
				initial_actor_distance=distance,
				eval_layout="solaris_two_actor_axis_v1"}
	end
	if task.episode_type == "straight_line_walk" then
		local records = site_selection.straight_line_layout(base, agent_count, scenario_seed)
		local record = records[index + 1]
		return {x=record.x,y=base.y+1,z=record.z}, record.yaw,
			{side=record.side, lateral_offset=record.lateral_offset,
				clearance=record.clearance}
	end
	if social_movement_episode[task.episode_type] then
		-- Movement activities are independent of the backing edit recipe. Place
		-- residents on the same certified inner ring that their protocol uses.
		local phase = (scenario_seed % 4) * math.pi / 2
		local angle = phase + 2 * math.pi * index / agent_count
		local dx, dz = math.floor(2 * math.sin(angle) + .5),
			math.floor(2 * math.cos(angle) + .5)
		return {x=base.x+dx,y=base.y+1,z=base.z+dz},
			math.atan2(-dx, -dz),
			{side=index, lateral_offset=0, clearance=2}
	end
	local min_x, max_x, min_z, max_z = task_horizontal_bounds()
	local center_x = math.floor((min_x + max_x) / 2)
	local center_z = math.floor((min_z + max_z) / 2)
	local rotation = scenario_seed % 4
	local direction = math.floor(scenario_seed / 4) % 2 == 0 and 1 or -1
	local side_orders = {
		[2] = {[0] = 0, [1] = 2},
		[3] = {[0] = 0, [1] = 1, [2] = 3},
		[4] = {[0] = 0, [1] = 1, [2] = 2, [3] = 3},
	}
	local canonical_side = (side_orders[agent_count] or side_orders[4])[index] or 0
	local side = (rotation + direction * canonical_side) % 4
	local jitter = ((scenario_seed + index * 97 + math.floor(scenario_seed / 17)) % 3) - 1
	local role = type(task.agent_roles) == "table"
		and task.agent_roles["agent" .. index] or nil
	local has_builder = false
	for _, candidate_role in pairs(task.agent_roles or {}) do
		if candidate_role == "builder" then has_builder = true break end
	end
	local clearance = has_builder and role ~= "builder" and 5 or 2
	local offsets = {
		[0] = {x = center_x + jitter, z = min_z - clearance, yaw = 0},
		[1] = {x = max_x + clearance, z = center_z + jitter, yaw = math.pi / 2},
		[2] = {x = center_x + jitter, z = max_z + clearance, yaw = math.pi},
		[3] = {x = min_x - clearance, z = center_z + jitter, yaw = -math.pi / 2},
	}
	local offset = offsets[side]
	return {x = base.x + offset.x, y = base.y + 1, z = base.z + offset.z}, offset.yaw,
		{side = side, lateral_offset = jitter, clearance = clearance}
end

local function scenario_spawn_records(base)
	local records = {}
	for index = 0, agent_count - 1 do
		local spawn, yaw, layout = scenario_spawn(index, base)
		for _, checked in ipairs((selected_site_plan or {}).spawn_positions or {}) do
			if checked.actor == index then spawn = checked end
		end
		table.insert(records, {agent = "agent" .. index, position = pos_record(spawn),
			yaw = yaw, side = layout.side, lateral_offset = layout.lateral_offset,
			clearance = layout.clearance})
	end
	return records
end

local function scenario_surface_spawn(spawn, max_radius, allow_fallback)
	-- Project to the nearest safe natural column, not merely the same x/z.
	-- Ring search avoids putting free-edit/combat actors inside a tree or over a
	-- cliff when their nominal task-ring coordinate is unsafe.
	for radius = 0, max_radius or 5 do
		for dx = -radius, radius do
			for dz = -radius, radius do
				if radius == 0 or math.abs(dx) == radius or math.abs(dz) == radius then
					for _, dy in ipairs({0,-1,1,-2,2,-3,3,-4,4,-5,5,-6,6,-7,7,-8,8}) do
						local ground = {x = spawn.x + dx, y = spawn.y - 1 + dy, z = spawn.z + dz}
						local foot = {x = ground.x, y = ground.y + 1, z = ground.z}
						local head = {x = ground.x, y = ground.y + 2, z = ground.z}
						local ground_name = minetest.get_node(ground).name
						local ground_def = minetest.registered_nodes[ground_name]
						local foot_def = minetest.registered_nodes[minetest.get_node(foot).name]
						local head_def = minetest.registered_nodes[minetest.get_node(head).name]
						local natural_ground = minetest.get_item_group(ground_name, "leaves") == 0
							and minetest.get_item_group(ground_name, "tree") == 0
						local solid = natural_ground and ground_def and ground_def.walkable == true
							and ground_def.buildable_to ~= true
						local foot_open = minetest.get_node(foot).name == "air" or foot_def
							and foot_def.buildable_to == true
							and (not foot_def.liquidtype or foot_def.liquidtype == "none")
						local head_open = minetest.get_node(head).name == "air" or head_def
							and head_def.buildable_to == true
							and (not head_def.liquidtype or head_def.liquidtype == "none")
						if solid and foot_open and head_open then
							return {x = foot.x, y = ground.y + 0.55, z = foot.z}
						end
					end
				end
			end
		end
	end
	if allow_fallback == false then return nil end
	return origin and {x = origin.x, y = origin.y + 1.5, z = origin.z}
		or {x = spawn.x, y = spawn.y + 0.5, z = spawn.z}
end

local function native_mob_spawn_position(base, spec)
	local min_x, max_x, min_z, max_z = task_horizontal_bounds()
	local center_x = math.floor((min_x + max_x) / 2)
	local center_z = math.floor((min_z + max_z) / 2)
	local side = math.floor(tonumber(spec.spawn_side) or 0) % 4
	local distance = tonumber(spec.spawn_distance) or 8
	local offsets = {
		[0] = {x = center_x, z = min_z - distance},
		[1] = {x = max_x + distance, z = center_z},
		[2] = {x = center_x, z = max_z + distance},
		[3] = {x = min_x - distance, z = center_z},
	}
	local target = minetest.get_player_by_name(spec.target_id or "agent0")
	local target_pos = target and target:get_pos() or nil
	if target_pos then
		local directions = {
			[0] = {x = 0, z = -1}, [1] = {x = 1, z = -1},
			[2] = {x = 1, z = 0}, [3] = {x = 1, z = 1},
			[4] = {x = 0, z = 1}, [5] = {x = -1, z = 1},
			[6] = {x = -1, z = 0}, [7] = {x = -1, z = -1},
		}
		local start = side * 2
		for radius = distance, 3, -1 do
			for attempt = 0, 7 do
				local delta = directions[(start + attempt) % 8]
				local candidate = {x = target_pos.x + delta.x * radius,
					y = target_pos.y, z = target_pos.z + delta.z * radius}
				local spawn = scenario_surface_spawn(candidate, 1, false)
				if spawn and math.abs(spawn.y - target_pos.y) <= 2.0 and minetest.line_of_sight(
						{x = spawn.x, y = spawn.y + 1.5, z = spawn.z},
						{x = target_pos.x, y = target_pos.y + 1.2, z = target_pos.z}) then
					return spawn
				end
			end
		end
	end
	for attempt = 0, 3 do
		local offset = offsets[(side + attempt) % 4]
		local spawn = scenario_surface_spawn(
			{x = base.x + offset.x, y = base.y + 1, z = base.z + offset.z}, 1, false)
		if spawn and (not target_pos or math.abs(spawn.y - target_pos.y) <= 2.0) then return spawn end
	end
	local offset = offsets[side]
	return scenario_surface_spawn(
		{x = base.x + offset.x, y = base.y + 1, z = base.z + offset.z}, 2, true)
end

local function spawn_native_mobs()
	if not origin then return end
	for index, spec in ipairs(task.native_mobs or {}) do
		local entity_name = spec.entity_name
		local id = spec.id or ("native_mob" .. tostring(index - 1))
		if type(entity_name) ~= "string" or not minetest.registered_entities[entity_name] then
			add_event("native_mob_spawn_failed", {id = id, entity_name = entity_name,
				reason = "entity_not_registered"})
		else
			local spawn = native_mob_spawn_position(origin, spec)
			local object = minetest.add_entity(spawn, entity_name)
			local entity = object and object:get_luaentity() or nil
			if not object or not entity then
				add_event("native_mob_spawn_failed", {id = id, entity_name = entity_name,
					reason = "add_entity_failed"})
			else
				entity._craftium_dataset_id = id
				entity._craftium_label = spec.mob_type or id
				entity._craftium_team = spec.team or "hostile"
				entity._craftium_weapon = spec.weapon or "unknown"
				entity._craftium_weapon_item = spec.weapon_item
				entity.can_despawn = false
				if spec.sunlight_safe == true then entity.ignited_by_sunlight = false end
				if spec.attack_mode == "melee" then
					entity.attack_type = "dogfight"
					entity.arrow = nil
					entity.shoot_arrow = nil
					entity.shooter_avoid_enemy = false
					entity.strafes = false
					entity.damage = tonumber(spec.damage) or entity.damage
					entity.reach = tonumber(spec.reach) or 2
					entity.attack_frequency = tonumber(spec.attack_frequency) or 1
					entity.animation = entity.animation or {}
					entity.animation.punch_start = 110
					entity.animation.punch_end = 130
					entity.animation.punch_speed = 25
					if type(spec.weapon_texture) == "string" then
						object:set_properties({textures = {
							"mobs_mc_empty.png", "mobs_mc_skeleton.png", spec.weapon_texture,
						}})
					end
				end
				native_mob_objects[id] = object
				local target = minetest.get_player_by_name(spec.target_id or "agent0")
				if target and entity.do_attack then entity:do_attack(target) end
				add_event("native_mob_spawned", {id = id, entity_name = entity_name,
					mob_type = spec.mob_type, weapon = spec.weapon,
					weapon_item = spec.weapon_item, attack_mode = spec.attack_mode,
					team = spec.team or "hostile", target = spec.target_id,
					position = pos_record(spawn)})
			end
		end
	end
end

local function schedule_native_mobs()
	if #(task.native_mobs or {}) == 0 then return end
	-- Python creates this marker only after every client has landed and passed
	-- camera calibration. Server-relative timers can expire while reset() is
	-- still returning and would let a hostile kill the calibration subject.
	local marker = io.open(combat_ready_path, "r")
	if not marker then return end
	marker:close()
	native_mobs_started = true
	spawn_native_mobs()
end

local function native_mob_id(object)
	local entity = object and object:get_luaentity() or nil
	return entity and entity._craftium_dataset_id or nil, entity
end

if mcl_damage and mcl_damage.register_on_damage then
	mcl_damage.register_on_damage(function(target, damage, reason)
		if not (scenario_mode and reason and damage > 0) then return end
		local source_id, source_entity = native_mob_id(reason.source)
		local weapon = source_entity and source_entity._craftium_weapon or "unknown"
		if reason.source and reason.source:is_player() then
			source_id = reason.source:get_player_name()
			local wielded = reason.source:get_wielded_item()
			if wielded and not wielded:is_empty() then weapon = wielded:get_name() end
		end
		if not source_id then return end
		local target_id = target:is_player() and target:get_player_name()
			or select(1, native_mob_id(target)) or "unknown"
		-- This callback is downstream of VoxeLibre's damage rules.  Keep it
		-- distinct from the engine punch/contact callback: a character can flash
		-- red on contact while invulnerability frames suppress the HP change.
		add_event("damage", {source = source_id, target = target_id, damage = damage,
			attack_type = reason.type or "unknown",
			weapon = weapon})
		if reason.type == "arrow" then
			add_event("projectile_hit", {source = source_id, target = target_id,
				damage = damage, projectile = "arrow"})
		end
	end)
end

if mcl_bows and mcl_bows.shoot_arrow then
	local original_shoot_arrow = mcl_bows.shoot_arrow
	mcl_bows.shoot_arrow = function(arrow_item, pos, dir, yaw, shooter, ...)
		local object = original_shoot_arrow(arrow_item, pos, dir, yaw, shooter, ...)
		local source_id, source_entity = native_mob_id(shooter)
		if source_id then
			add_event("projectile_spawn", {source = source_id,
				weapon = source_entity._craftium_weapon or "bow",
				projectile = arrow_item or "mcl_bows:arrow", position = pos_record(pos)})
		end
		return object
	end
end

local function mod_texture_exists(filename)
	local modpath = minetest.get_modpath("miworld_task")
	if not modpath or type(filename) ~= "string" or filename == "" then return false end
	local handle = io.open(modpath .. "/textures/" .. filename, "rb")
	if handle then
		handle:close()
		return true
	end
	return false
end

local function deterministic_skin_index(catalog_name, fallback_seed, agent_index)
	local numeric = tonumber(tostring(catalog_name):match("(%d+)$"))
	if numeric ~= nil then return numeric end
	if type(catalog_name) == "string" and #catalog_name > 0 then
		local acc = 0
		for i = 1, #catalog_name do
			acc = (acc * 31 + string.byte(catalog_name, i)) % 997
		end
		return acc % 64
	end
	return (fallback_seed * 37 + agent_index * 17) % 64
end

local function apply_dataset_skin(player, name)
	if not (mcl_skins and mcl_skins.player_skins and mcl_skins.update_player_skin) then return end
	if type(task.agent_kinds) ~= "table" or task.agent_kinds[name] ~= "human_like" then return end
	local catalog_name = type(task.skin_catalog_ids) == "table" and task.skin_catalog_ids[name] or ""
	local default_skins = {
		["solaris-v1-technoblade"] = {texture="miworld_skin_solaris_technoblade_legacy.png", slim=false},
		["solaris-v1-test"] = {texture="miworld_skin_solaris_test_legacy.png", slim=false},
		["human-default-v1-steve-wide"] = {texture="miworld_skin_steve_wide_legacy.png", slim=false},
		["human-default-v1-steve-slim"] = {texture="miworld_skin_steve_slim_legacy.png", slim=true},
		["human-default-v1-alex-wide"] = {texture="miworld_skin_alex_wide_legacy.png", slim=false},
		["human-default-v1-alex-slim"] = {texture="miworld_skin_alex_slim_legacy.png", slim=true},
		["human-default-v1-ari-wide"] = {texture="miworld_skin_ari_wide_legacy.png", slim=false},
		["human-default-v1-ari-slim"] = {texture="miworld_skin_ari_slim_legacy.png", slim=true},
		["human-default-v1-efe-wide"] = {texture="miworld_skin_efe_wide_legacy.png", slim=false},
		["human-default-v1-efe-slim"] = {texture="miworld_skin_efe_slim_legacy.png", slim=true},
		["human-default-v1-kai-wide"] = {texture="miworld_skin_kai_wide_legacy.png", slim=false},
		["human-default-v1-kai-slim"] = {texture="miworld_skin_kai_slim_legacy.png", slim=true},
		["human-default-v1-makena-wide"] = {texture="miworld_skin_makena_wide_legacy.png", slim=false},
		["human-default-v1-makena-slim"] = {texture="miworld_skin_makena_slim_legacy.png", slim=true},
		["human-default-v1-noor-wide"] = {texture="miworld_skin_noor_wide_legacy.png", slim=false},
		["human-default-v1-noor-slim"] = {texture="miworld_skin_noor_slim_legacy.png", slim=true},
		["human-default-v1-sunny-wide"] = {texture="miworld_skin_sunny_wide_legacy.png", slim=false},
		["human-default-v1-sunny-slim"] = {texture="miworld_skin_sunny_slim_legacy.png", slim=true},
		["human-default-v1-zuri-wide"] = {texture="miworld_skin_zuri_wide_legacy.png", slim=false},
		["human-default-v1-zuri-slim"] = {texture="miworld_skin_zuri_slim_legacy.png", slim=true},
	}
	local default_skin = default_skins[catalog_name]
	if default_skin and mod_texture_exists(default_skin.texture) then
		if mcl_skins.register_simple_skin and mcl_skins.texture_to_simple_skin
				and not mcl_skins.texture_to_simple_skin[default_skin.texture] then
			mcl_skins.register_simple_skin({
				texture = default_skin.texture, slim_arms = default_skin.slim,
			})
		end
		mcl_skins.player_skins[player] = {
			simple_skins_id = default_skin.texture, cape = "blank.png",
		}
		mcl_skins.save(player)
		mcl_skins.update_player_skin(player)
		return
	end
	-- Fall back to VoxeLibre's built-in deterministic procedural skin generator
	-- when optional Mojang/Solaris skin PNGs are absent or archived IDs are replayed.
	local index = tonumber(name:match("%d+")) or 0
	local catalog_id = deterministic_skin_index(catalog_name, scenario_seed, index)
	local template = catalog_id % 2 == 0 and mcl_skins.template1 or mcl_skins.template2
	if type(template) ~= "table" then return end
	local skin = table.copy(template)
	skin.simple_skins_id = nil
	local function choose(values, divisor)
		if type(values) ~= "table" or #values == 0 then return nil end
		return values[(math.floor(catalog_id / divisor) % #values) + 1]
	end
	skin.base_color = choose(mcl_skins.base_color, 1) or skin.base_color
	skin.eye = choose(mcl_skins.eye, 3) or skin.eye
	skin.mouth = choose(mcl_skins.mouth, 5) or skin.mouth
	skin.top = choose(mcl_skins.top, 7) or skin.top
	skin.bottom = choose(mcl_skins.bottom, 11) or skin.bottom
	skin.footwear = choose(mcl_skins.footwear, 13) or skin.footwear
	skin.hair = choose(mcl_skins.hair, 17) or skin.hair
	skin.headwear = choose(mcl_skins.headwear, 19) or skin.headwear
	skin.top_color = choose(mcl_skins.color, 2) or skin.top_color
	skin.bottom_color = choose(mcl_skins.color, 4) or skin.bottom_color
	skin.hair_color = choose(mcl_skins.color, 6) or skin.hair_color
	mcl_skins.player_skins[player] = skin
	mcl_skins.save(player)
	mcl_skins.update_player_skin(player)
end

local function position_player(player)
	if not origin then return end
	local name = player:get_player_name()
	apply_dataset_skin(player, name)
	if scenario_mode and player:get_hp() <= 0 then
		respawn_scenario_player(player)
		core.close_formspec(name, "__builtin:death")
		minetest.after(0, function()
			if player and player:is_player() and restore_death_hud then
				restore_death_hud(player)
			end
		end)
		add_event("initialization_respawn", {actor = name})
	end
	local spawn_distance = tonumber(task.spawn_distance)
		or (task.layout == "staircase" and 1 or (task.layout == "fill_hole" and 2 or 3))
	if scenario_mode and name:match("^agent%d+$") then
		local index = tonumber(name:match("%d+")) or 0
		local spawn, _ = scenario_spawn(index, origin, spawn_distance)
		local role = type(task.agent_roles) == "table" and task.agent_roles[name] or nil
		-- Engine-controlled monsters see every Craftium slot as a player. Hide the
		-- player-shaped hostile slot from mob target selection so skeletons keep the
		-- same hostile team semantics as zombies.
		if role == "hostile_npc" and mcl_mobs and mcl_mobs.invis then
			mcl_mobs.invis[name] = true
		end
		if task.scenario_protocol == "appearance_counterfactual" then
			player:set_pos({x=spawn.x,y=origin.y+0.5,z=spawn.z})
			player:set_velocity({x=0,y=0,z=0})
			player:set_physics_override({gravity=0})
		elseif role == "builder" or selected_site_plan then
			-- Use the assessed spawn for every slot; do not independently
			-- relocate a roamer onto a different surface after site validation.
			local checked = nil
            for _, pos in ipairs((selected_site_plan or {}).spawn_positions or {}) do
                if pos.actor == index then checked = pos; break end
            end
            player:set_pos(checked or {x=spawn.x,y=origin.y+.55,z=spawn.z})
            player:set_velocity({x=0,y=0,z=0})
            player:set_physics_override({gravity=1})
		elseif task.combat_enabled then
			local checked = scenario_surface_spawn(spawn, 1, false)
			player:set_pos(checked or {x = origin.x, y = origin.y + 1.55, z = origin.z})
		else
			player:set_pos(scenario_surface_spawn(spawn))
		end
	elseif name == "agent0" then
		player:set_pos({x = origin.x - (cooperative and 1.0 or 0),
			y = origin.y + 1.5, z = origin.z - spawn_distance})
	elseif cooperative and name == "agent1" then
		local far_z = origin.z
		for _, record in ipairs(targets) do far_z = math.max(far_z, record.target.z) end
		player:set_pos({x = origin.x + 1.0, y = origin.y + 1.5, z = far_z + spawn_distance})
	else
		player:set_pos({x = origin.x, y = origin.y + 3.5, z = origin.z - 6})
	end
	local look_yaw = cooperative and name == "agent1" and math.pi or 0
	if scenario_mode and name:match("^agent%d+$") then
		local index = tonumber(name:match("%d+")) or 0
		local _, spawn_yaw = scenario_spawn(index, origin, spawn_distance)
		look_yaw = spawn_yaw
	end
	player:set_look_horizontal(look_yaw)
	-- Solaris evaluation opens with both cameras already on the shared horizon.
	-- The generic 18-degree downward task pose otherwise causes both views to
	-- whip upward together during the first recorded frames.
	local look_pitch = task.eval_benchmark == "solaris_compatible_v1" and 4
		or ((name == "agent0" or controlled_multiplayer) and 18 or 12)
	player:set_look_vertical(math.rad(look_pitch))
	equip_player(player)
	-- Positioning is initialization-only. Clear any death UI left by a fatal
	-- provisional spawn even when another callback has already restored HP.
	core.close_formspec(name, "__builtin:death")
	minetest.after(0, function()
		if player and player:is_player() and restore_death_hud then
			restore_death_hud(player)
		end
	end)
	-- Clients join at the engine's provisional spawn while agent0 searches for a
	-- natural site. Keep the short initialization guard through camera calibration:
	-- an engine physics tick immediately after teleport can otherwise kill a client
	-- using momentum/fall state inherited from the provisional spawn. Combat does
	-- not begin until after calibration, so normal damage is restored beforehand.
	restore_scenario_hp(player, 20)
	local positioned_name = name
	minetest.after(3.0, function()
		local positioned_player = minetest.get_player_by_name(positioned_name)
		if not positioned_player then return end
		restore_scenario_hp(positioned_player, 20)
		positioned_player:set_armor_groups({fleshy = 100})
		positioned_player:set_physics_override({gravity = 1})
		add_event("initialization_guard_released", {actor = positioned_name})
	end)
	add_event("player_positioned", {actor = name, position = pos_record(player:get_pos())})
end

local function walkable_node(pos)
	local node = minetest.get_node(pos)
	if node.name == "ignore" then return false end
	local definition = minetest.registered_nodes[node.name]
	return definition and definition.walkable == true and definition.buildable_to ~= true
		and minetest.get_item_group(node.name, "leaves") == 0
		and minetest.get_item_group(node.name, "tree") == 0
end

local function open_node(pos)
	local node = minetest.get_node(pos)
	if node.name == "air" then return true end
	local definition = minetest.registered_nodes[node.name]
	return definition and definition.buildable_to == true
		and (not definition.liquidtype or definition.liquidtype == "none")
end

-- A built log is a legitimate attachment face even though a tree is not a
-- suitable natural spawn foundation. Keep these two policies independent.
local function placement_support_node(pos)
	return site_selection.can_support(minetest, pos)
end

local function safe_surface_y(x, z, center_y)
	for dy = 4, -4, -1 do
		local y = center_y + dy
		if walkable_node({x = x, y = y, z = z})
				and open_node({x = x, y = y + 1, z = z})
				and open_node({x = x, y = y + 2, z = z}) then
			return y
		end
	end
	return nil
end

local function movement_site_is_usable(base)
	local samples = {
		{2, 0}, {-2, 0}, {0, 2}, {0, -2},
		{2, 2}, {2, -2}, {-2, 2}, {-2, -2},
	}
	local heights = {base.y}
	for _, offset in ipairs(samples) do
		local y = safe_surface_y(base.x + offset[1], base.z + offset[2], base.y)
		if y then table.insert(heights, y) end
	end
	-- Circular and reciprocal movement needs a connected-looking patch in every
	-- direction. Allowing two missing samples admitted sites beside cliffs: the
	-- numeric trajectory could still pass while one actor stared into a wall.
	-- GoalNear has a one-node horizontal arrival radius, so one obstructed ring
	-- sample can be safely skirted without invalidating the natural site.
	local orbit = task.episode_type == "orbit"
	-- Orbit addresses every cardinal and diagonal ring sample repeatedly. It
	-- needs the complete ring. Every movement/combat site must be near-level:
	-- the voxel A* controller only supports one-node vertical transitions.
	local required = orbit and (#samples + 1) or 8
	if #heights < required then return false end
	local low, high = heights[1], heights[1]
	for _, y in ipairs(heights) do low = math.min(low, y); high = math.max(high, y) end
	return high - low <= 1
end

local function scenario_has_builder()
	for _, role in pairs(task.agent_roles or {}) do
		if role == "builder" then return true end
	end
	return false
end

local function natural_site_is_usable(base, work_halo)
    if (minetest.get_natural_light({x=base.x,y=base.y+2,z=base.z}, .5) or 0)<8 then return false end
	work_halo = work_halo or 0
	-- Roaming and combat protocols use the natural terrain itself and do not
	-- execute the task geometry. Their individual spawns are projected onto the
	-- local surface later, so requiring a large level rectangle here rejects most
	-- perfectly usable worlds and biases the data toward plains.
	if scenario_mode and not scenario_has_builder() then
		local base_ok = walkable_node(base)
			and open_node({x = base.x, y = base.y + 1, z = base.z})
			and open_node({x = base.x, y = base.y + 2, z = base.z})
		if not base_ok then return false end
		if social_movement_episode[task.episode_type] then
			return movement_site_is_usable(base)
		end
		if task.combat_enabled then return movement_site_is_usable(base) end
		return true
	end
	local excavated_targets = {}
	local min_x, max_x, min_z, max_z = task_horizontal_bounds()
	for _, component in ipairs(task.components or {}) do
		if (component.operation or task.operation) == "dig" then
			for _, offset in ipairs(component.target_offsets or {}) do
				excavated_targets[table.concat(offset, ",")] = true
			end
		end
	end
	for _, component in ipairs(task.components or {}) do
		local operation = component.operation or task.operation
		for _, offset in ipairs(component.target_offsets or {}) do
			local target = {x = base.x + offset[1], y = base.y + offset[2], z = base.z + offset[3]}
			if operation == "place" then
				if not excavated_targets[table.concat(offset, ",")] and not open_node(target) then
					return false
				end
				if offset[2] == 1 and not walkable_node({x = target.x, y = base.y, z = target.z}) then
					return false
				end
			end
		end
	end
	-- Keep a small, naturally occurring work pad around the task. This prevents
	-- scripted workers walking straight off a cliff while retaining the biome and
	-- terrain outside the immediate interaction area.
	for x = base.x + min_x - work_halo, base.x + max_x + work_halo do
		for z = base.z + min_z - work_halo, base.z + max_z + work_halo do
			if not walkable_node({x = x, y = base.y, z = z})
					or not open_node({x = x, y = base.y + 1, z = z})
					or not open_node({x = x, y = base.y + 2, z = z}) then
				return false
			end
		end
	end
	local spawn_distance = tonumber(task.spawn_distance)
		or (task.layout == "staircase" and 1 or (task.layout == "fill_hole" and 2 or 3))
	local spawn_positions = {}
	if scenario_mode then
		for index = 0, agent_count - 1 do
			local role = type(task.agent_roles) == "table"
				and task.agent_roles["agent" .. index] or nil
			-- Before the safety terrace is created, only builder starts need the
			-- strict level-pad check. Other roles are projected onto their local
			-- surface after setup and deliberately begin farther away.
			if not scenario_has_builder() or role == "builder" then
				local spawn, _ = scenario_spawn(index, base, spawn_distance)
				table.insert(spawn_positions, spawn)
			end
		end
	else
		table.insert(spawn_positions, {x = base.x, y = base.y + 1, z = base.z - spawn_distance})
	end
	if cooperative then
		local far_z = base.z
		for _, component in ipairs(task.components or {}) do
			for _, offset in ipairs(component.target_offsets or {}) do
				far_z = math.max(far_z, base.z + offset[3])
			end
		end
		table.insert(spawn_positions, {x = base.x + 1, y = base.y + 1, z = far_z + spawn_distance})
	end
	for _, pos in ipairs(spawn_positions) do
		if not walkable_node({x = pos.x, y = base.y, z = pos.z})
				or not open_node(pos)
				or not open_node({x = pos.x, y = pos.y + 1, z = pos.z}) then
			return false
		end
	end
	return true
end

local function clear_worksite_decorations(base)
	local min_x, max_x, min_z, max_z = task_horizontal_bounds()
	local cleared = 0
	for x = base.x + min_x - 2, base.x + max_x + 2 do
		for z = base.z + min_z - 2, base.z + max_z + 2 do
			for y = base.y + 1, base.y + 2 do
				local pos = {x = x, y = y, z = z}
				local node = minetest.get_node(pos)
				local definition = minetest.registered_nodes[node.name]
				if node.name ~= "air" and definition and definition.buildable_to == true then
					minetest.set_node(pos, {name = "air"})
					cleared = cleared + 1
				end
			end
		end
	end
	if cleared > 0 then
		add_event("worksite_decorations_cleared", {count = cleared})
	end
	return cleared
end

local function prepare_appearance_arena(base)
	-- S11 is a causal appearance diagnostic. Natural cliffs, vegetation,
	-- liquids, and ABMs must not become hidden variant axes. The v1 17x17
	-- clearing could refill from an ocean immediately outside its edge and push
	-- the supposedly fixed actors apart. Keep a distant solid retaining ring so
	-- even an underwater natural-site seed remains dry for the whole episode.
	for dx = -24, 24 do
		for dz = -24, 24 do
			minetest.set_node({x=base.x+dx,y=base.y-1,z=base.z+dz},
				{name="mcl_core:dirt"})
			minetest.set_node({x=base.x+dx,y=base.y,z=base.z+dz},
				{name="mcl_core:dirt_with_grass"})
			for dy = 1, 8 do
				local boundary = math.abs(dx) == 24 or math.abs(dz) == 24
				minetest.set_node({x=base.x+dx,y=base.y+dy,z=base.z+dz}, {
					name=boundary and "mcl_core:dirt" or "air"})
			end
		end
	end
	add_event("appearance_arena_prepared", {
		origin=pos_record(base), radius=24, height=8, policy="sealed_47x47_v2"})
end

local function prepare_controlled_village(base)
	-- Presentation-only village scenes carry houses and roads in initial_nodes.
	-- Establish one explicit, level village terrace before those nodes are
	-- applied; subsequent builder edits and combat still use the normal runtime.
	local min_x, max_x, min_z, max_z = task_horizontal_bounds()
	local padding = 6
	for x = base.x + min_x - padding, base.x + max_x + padding do
		for z = base.z + min_z - padding, base.z + max_z + padding do
			for y = base.y - 3, base.y - 1 do
				minetest.set_node({x=x,y=y,z=z}, {name="mcl_core:dirt"})
			end
			minetest.set_node({x=x,y=base.y,z=z}, {name="mcl_core:dirt_with_grass"})
			for y = base.y + 1, base.y + 8 do
				minetest.set_node({x=x,y=y,z=z}, {name="air"})
			end
		end
	end
	add_event("controlled_village_prepared", {
		origin=pos_record(base), min_x=min_x-padding, max_x=max_x+padding,
		min_z=min_z-padding, max_z=max_z+padding, height=8,
		policy="controlled_village_terrace_v1"})
end

local function prepare_native_village(base)
	-- Build an authentic VoxeLibre village beside the task using the same
	-- generator that mapgen and the privileged village tool call.  Keeping the
	-- construction pad just outside the town center prevents the demo task from
	-- overwriting a generated building while leaving roads and buildings in view.
	if not settlements or not settlements.build_village_at then
		add_event("native_village_failed", {reason="generator_unavailable"})
		return false
	end
	local offset = task.native_village_offset or {20, 0, 20}
	local center = {
		x = base.x + (tonumber(offset[1]) or 20),
		y = base.y + (tonumber(offset[2]) or 0),
		z = base.z + (tonumber(offset[3]) or 20),
	}
	local seed = math.floor(math.abs(tonumber(task.native_village_seed)
		or scenario_seed)) % 32768
	local plan = settlements.build_village_at(center, seed)
	if not plan or #plan == 0 then
		add_event("native_village_failed", {
			center=pos_record(center), seed=seed, reason="no_site_plan"})
		return false
	end
	local counts = {}
	local buildings = {}
	for _, record in ipairs(plan) do
		counts[record.name] = (counts[record.name] or 0) + 1
		buildings[#buildings + 1] = {
			name=record.name, position=pos_record(record.pos), rotation=record.rotat}
	end
	add_event("native_village_prepared", {
		center=pos_record(center), seed=seed, building_count=#plan,
		building_counts=counts, buildings=buildings,
		policy="mcl_villages_native_generator_v1"})
	return true
end

local function prepare_solaris_village(base)
	-- Evaluation-only Java-plains visual proxy. Unlike mcl_villages this grows
	-- sparse houses from streets and a meeting point, and it never changes the
	-- village generator used by ordinary MI-World scenarios.
	local offset = task.solaris_village_offset or {104, 0, 0}
	local center = {
		x = base.x + (tonumber(offset[1]) or 104),
		y = base.y + (tonumber(offset[2]) or 0),
		z = base.z + (tonumber(offset[3]) or 0),
	}
	local seed = math.floor(math.abs(tonumber(task.solaris_village_seed)
		or scenario_seed)) % 32768
	local ok, plan = pcall(solaris_village.build, center, offset, seed)
	if not ok or not plan or not plan.buildings then
		add_event("solaris_village_failed", {
			center=pos_record(center), seed=seed,
			reason=ok and "no_site_plan" or tostring(plan)})
		return false
	end
	local buildings = {}
	for _, record in ipairs(plan.buildings) do
		buildings[#buildings + 1] = {
			name=record.name, position=pos_record(record.position),
			door_direction=record.door_direction,
		}
	end
	add_event("solaris_village_prepared", {
		center=pos_record(plan.center or center), seed=seed,
		building_count=#buildings, building_counts=plan.building_counts,
		buildings=buildings, road_segments=plan.road_segments,
		decoration_counts=plan.decoration_counts,
		footprint=plan.footprint, policy=plan.policy})
	return true
end

local function find_natural_site(initial)
	local initial_y = initial.y - 1
	local fallback = nil
	local best_clear = nil
	for radius = 0, 64, 2 do
		local ring = {}
		for dx = -radius, radius do
			for dz = -radius, radius do
				if radius == 0 or math.abs(dx) == radius or math.abs(dz) == radius then
					table.insert(ring, {x = dx, z = dz})
				end
			end
		end
		local count = #ring
		local start = count > 0 and ((scenario_seed + radius * 131) % count) or 0
		local direction = math.floor(scenario_seed / 7 + radius) % 2 == 0 and 1 or -1
		for step = 0, count - 1 do
			local index = ((start + direction * step) % count) + 1
			local offset = ring[index]
			for dy = 48, -32, -1 do
				local candidate = {x = initial.x + offset.x, y = initial_y + dy,
					z = initial.z + offset.z}
				if task_has_requirement("controlled_village_scene")
						or task_has_requirement("native_village_scene") then
					if walkable_node(candidate)
							and open_node({x=candidate.x,y=candidate.y+1,z=candidate.z})
							and open_node({x=candidate.x,y=candidate.y+2,z=candidate.z})
							and (minetest.get_natural_light({x=candidate.x,y=candidate.y+2,z=candidate.z}, .5) or 0) >= 8 then
						return candidate,
							task_has_requirement("native_village_scene")
								and "native_village_anchor" or "controlled_village_anchor",
							nil
					end
				elseif task.episode_type == "straight_line_walk" then
					local plan = site_selection.assess_straight_line(
						minetest, candidate, agent_count, scenario_seed)
					if plan then
						selected_site_plan = plan
						return candidate, "natural_straight_lane", nil
					end
				elseif scenario_has_builder() then
                    local min_x, max_x, min_z, max_z = task_horizontal_bounds()
                    local height = 2
                    for _, c in ipairs(task.components or {}) do
                        for _, o in ipairs(c.target_offsets or {}) do height = math.max(height, o[2] + 1) end
                    end
                    local spawns = {}
                    for actor = 0, agent_count - 1 do
                        -- Every recorded player needs a safe connected start,
                        -- including roamers/NPC slots outside the building pad.
                        local spawn = scenario_spawn(actor, candidate, 3)
                        spawn.actor = actor
                        spawns[#spawns + 1] = spawn
                    end
                    local footprint = nil
                    if task.layout == "resource_field" then
                        footprint = {}
                        for _, c in ipairs(task.components or {}) do
                            for _, o in ipairs(c.target_offsets or {}) do footprint[#footprint+1] = o end
                        end
                    end
                    local plan = nil
                    if not task.combat_enabled or movement_site_is_usable(candidate) then
                        plan = site_selection.assess(minetest, candidate,
                            {min_x,max_x,min_z,max_z,height}, spawns,
                            tonumber(task.site_clear_budget) or 6, footprint)
                    end
                    if plan then
                        if #plan.clear == 0 then
                            selected_site_plan = plan
                            return candidate, "natural_direct", 2
                        end
                        if not best_clear or #plan.clear < #best_clear.plan.clear then
                            best_clear = {base=candidate, plan=plan}
                        end
                    end
                else
				if natural_site_is_usable(candidate, 2) then
					if scenario_has_builder() then
						return candidate, "natural_halo_2", 2
					end
					return candidate, "natural_surface", nil
				end
				if not fallback and natural_site_is_usable(candidate, 0) then
					fallback = candidate
				end
				if not fallback and scenario_has_builder() and walkable_node(candidate)
						and open_node({x = candidate.x, y = candidate.y + 1, z = candidate.z})
						and open_node({x = candidate.x, y = candidate.y + 2, z = candidate.z}) then
					fallback = candidate
				end
				end
			end
		end
	end
	if best_clear then
		selected_site_plan = best_clear.plan
		return best_clear.base, "natural_minor_cleanup", 2
	end
	if fallback then return fallback, "natural_footprint_fallback", 0 end
	return nil, "none", 0
end

local function add_site_cleanup(base, plan)
    if not plan or #plan.clear == 0 then return end
    local offsets, materials, actors = {}, {}, {}
    local builders = {}
    for i = 0, agent_count - 1 do
        if (task.agent_roles or {})["agent" .. i] == "builder" then builders[#builders+1] = "agent" .. i end
    end
    for i, p in ipairs(plan.clear) do
        offsets[i] = {p.x-base.x, p.y-base.y, p.z-base.z}
        materials[i] = p.node
        actors[i] = builders[(i-1) % #builders + 1]
    end
    table.insert(task.components, 1, {component_id="site_cleanup", operation="dig",
        site_preparation=true, component_text="Clear the small obstacles from the building site.",
        target_offsets=offsets, target_materials=materials, target_actors=actors,
        material=materials[1], target_count=#offsets})
    task.site_preparation = {method="player_dig", count=#offsets, offsets=offsets}
    task.target_count = (tonumber(task.target_count) or 0) + #offsets
    add_event("site_cleanup_planned", {count=#offsets, offsets=offsets, method="player_dig"})
end

local function clear_unplanned_combat_entities(base)
	if not task.combat_enabled then return end
	local cleared = 0
	for _, object in ipairs(minetest.get_objects_inside_radius(base, 48)) do
		if not object:is_player() then
			local entity = object:get_luaentity()
			-- Planned native mobs are spawned only after setup and calibration, so
			-- every non-player entity present here belongs to ambient world state.
			if entity then
				object:remove()
				cleared = cleared + 1
			end
		end
	end
	if cleared > 0 then add_event("ambient_entities_cleared", {count=cleared}) end
end

local function setup(player, requested_anchor)
	if task.eval_benchmark == "solaris_compatible_v1" then
		local expected = task.eval_world_type == "superflat" and "flat" or "v7"
		local actual = minetest.get_mapgen_setting("mg_name")
		if actual ~= expected then
			add_event("task_failed", {reason="eval_world_type_mismatch",
				expected_mapgen=expected, actual_mapgen=actual})
			return false
		end
	end
	local search_anchor = requested_anchor or vector.round(player:get_pos())
	selected_site_plan = nil
	local site_quality, work_halo
	origin, site_quality, work_halo = find_natural_site(search_anchor)
	if not origin then
		return false
	end
	local cleared = 0
	local solid_modified = false
	local background_modified = false
	if task.eval_benchmark == "solaris_compatible_v1"
			and task.eval_background_variant == "native_village_distant" then
		if not prepare_native_village(origin) then return false end
		background_modified = true
	elseif task.eval_benchmark == "solaris_compatible_v1"
			and task.eval_background_variant == "solaris_plains_village_distant" then
		if not prepare_solaris_village(origin) then return false end
		background_modified = true
	end
	if task.scenario_protocol == "appearance_counterfactual" then
		prepare_appearance_arena(origin)
		cleared = 1
		solid_modified = true
	elseif task_has_requirement("controlled_village_scene") then
		prepare_controlled_village(origin)
		cleared = 1
		solid_modified = true
	elseif task_has_requirement("native_village_scene") then
		if not prepare_native_village(origin) then return false end
		cleared = 1
		solid_modified = true
	elseif scenario_has_builder() then
        add_site_cleanup(origin, selected_site_plan)
    else
        cleared = clear_worksite_decorations(origin)
    end
	clear_unplanned_combat_entities(origin)
	add_event("natural_site_selected", {origin=pos_record(origin), search_radius=64,
		eval_world_type=task.eval_world_type,
		terrain_modified=cleared > 0 or background_modified,
		solid_terrain_modified=solid_modified,
		background_modified=background_modified, work_halo=work_halo,
        site_quality=site_quality, selection_order="direct_before_minor_cleanup",
        planned_clear_count=selected_site_plan and #selected_site_plan.clear or 0,
        search_anchor=pos_record(search_anchor), spawn_layout=scenario_spawn_records(origin)})
	apply_initial_nodes(origin)
	make_targets(origin)
	position_player(player)
	schedule_native_mobs()
	initialized = true
	last_target_progress = elapsed
	add_event("task_started", {origin = pos_record(origin), target_count = #targets,
		hotbar_palette = palette, agent_weapons = task.agent_weapons})
	add_event("component_started", component_record(active_component))
	return true
end

local function task_player()
	for _, player in ipairs(minetest.get_connected_players()) do
		if player:get_player_name() == "agent0" then return player end
	end
	return nil
end

local function position_other_players()
	if not origin then return end
	for _, player in ipairs(minetest.get_connected_players()) do
		if player:get_player_name() ~= "agent0" then
			position_player(player)
		end
	end
end

local function target_records(player)
	local records = {}
	if not initialized then return records end
	local eye = eye_position(player)
	local active_min_y = nil
	if task.layout == "staircase" then
		for _, record in ipairs(targets) do
			if record.component_index == active_component and not target_done(record)
					and (not active_min_y or record.target.y < active_min_y) then
				active_min_y = record.target.y
			end
		end
	end
	for _, record in ipairs(targets) do
		if (record.component_index == active_component or pipeline_dig_fill) and not target_done(record)
				and actor_may_work(record, player:get_player_name()) then
			local layer_ready = not active_min_y or record.target.y == active_min_y
			-- Aim at the exposed top surface. A low center ray crosses the
			-- neighboring ground first and cannot be fixed by repeated rotation.
			-- Decorations are now explicit physical cleanup targets.
			local aim_y = record.operation == "dig" and 0.495 or 0.45
			local aim = {x = record.target.x, y = record.target.y + aim_y, z = record.target.z}
			local support = record.target
			local ready = layer_ready
			local visible = false
			if record.operation == "dig" then
                local def = minetest.registered_nodes[minetest.get_node(record.target).name] or {}
                local points = def.walkable and not def.buildable_to
                    and {{0,.495,0},{-.495,0,0},{.495,0,0},{0,0,-.495},{0,0,.495}}
                    or {{0,0,0},{0,-.2,0},{0,.2,0}}
                aim = vector.add(record.target, {x=points[1][1],y=points[1][2],z=points[1][3]})
                for _, point in ipairs(points) do
                    local candidate = vector.add(record.target,{x=point[1],y=point[2],z=point[3]})
                    local hit = first_node_on_ray(eye,candidate)
                    if hit and same_pos(hit.under,pos_record(record.target)) then
                        aim,visible = candidate,true
                        break
                    end
                end
			else
				ready = false
					local all_directions = {
						{x = 0, y = -1, z = 0}, {x = -1, y = 0, z = 0},
						{x = 1, y = 0, z = 0}, {x = 0, y = 0, z = -1},
						{x = 0, y = 0, z = 1}, {x = 0, y = 1, z = 0},
					}
					local below = vector.add(record.target, {x = 0, y = -1, z = 0})
					local directions = all_directions
					-- Use any face whose ray hits the exact intended destination.
					-- A top-only rule hides valid side faces behind completed roof rows.
				local fallback = nil
				for _, direction in ipairs(directions) do
					local candidate = vector.add(record.target, direction)
					if placement_support_node(candidate) then
						local candidate_aim = vector.add(candidate, vector.multiply(direction, -0.49))
						fallback = fallback or {support = candidate, aim = candidate_aim}
						local hit = first_node_on_ray(eye, candidate_aim)
						if hit and same_pos(hit.under, pos_record(candidate))
								and same_pos(hit.above, pos_record(record.target)) then
							support = candidate
							aim = candidate_aim
							visible = true
							break
						end
					end
				end
				if not visible and fallback then
					support = fallback.support
					aim = fallback.aim
				end
				ready = layer_ready and fallback ~= nil and pipeline_record_ready(record)
			end
			if record.work_revision ~= #events or not record.work_time or elapsed-record.work_time>2 then
				record.work_positions = work_positions.find(minetest,record.target,record.operation,origin.y,
					first_node_on_ray,function(p) return placed_target_cells[pos_key(p)] end)
				record.work_revision,record.work_time = #events,elapsed
			end
			local poses = {}
			for _, p in ipairs(record.work_positions or {}) do
				local occupied = false
				for _, other in ipairs(minetest.get_connected_players()) do
					local q=other:get_pos()
					if other:get_player_name()~=player:get_player_name() and math.abs(q.y-p.y)<1.8
						and (q.x-p.x)^2+(q.z-p.z)^2<.8^2 then occupied=true end
				end
				if not occupied then poses[#poses+1]=p end
			end
			table.sort(poses,function(a,b) return vector.distance(eye,a)<vector.distance(eye,b) end)
			while #poses>16 do table.remove(poses) end
			local exported_actor = effective_actor(record)
			if exported_actor ~= player:get_player_name()
					and actor_may_work(record, player:get_player_name()) then
				exported_actor = player:get_player_name()
			end
			local dig_tool_item = nil
			if record.operation == "dig" then
				local node_id = minetest.get_content_id(minetest.get_node(record.target).name)
				dig_tool_item = iron_shovel_diggable_id_set[node_id]
					and "mcl_tools:shovel_iron" or "mcl_tools:pick_iron"
			end
			table.insert(records, {target = pos_record(record.target), aim = aim,
				work_positions = poses,
				support = pos_record(support), operation = record.operation, ready = ready,
				dig_tool_item = dig_tool_item,
				visible = visible, distance = vector.distance(eye, aim),
				target_order = record.target_order, assigned_actor = exported_actor,
				original_actor = record.assigned_actor})
		end
	end
	table.sort(records, function(a, b) return a.distance < b.distance end)
	return records
end

local function sync_place_and_mine_tool(player, records)
	local desired = "mcl_tools:pick_iron"
	if task.episode_type == "place_and_mine" then
		for _, record in ipairs(records or {}) do
			if record.operation == "dig" and record.ready and record.dig_tool_item then
				desired = record.dig_tool_item
				break
			end
		end
		local inv = player:get_inventory()
		local current = inv:get_stack("main", 1)
		if current:get_name() ~= desired then
			inv:set_stack("main", 1, ItemStack(desired))
		end
	end
	return desired
end

local function write_state(player)
	local eye = eye_position(player)
	local look = player:get_look_dir()
	local crosshair = first_node_on_ray(eye, vector.add(eye, vector.multiply(look, 6.0)))
	local remaining = 0
	for _, record in ipairs(targets) do if not target_done(record) then remaining = remaining + 1 end end
	while initialized and active_component <= #(task.components or {}) and component_done(active_component) do
		add_event("component_completed", component_record(active_component))
		active_component = active_component + 1
		if active_component <= #(task.components or {}) then
			add_event("component_started", component_record(active_component))
		end
	end
	if initialized and remaining == 0 and not completed then
		completed = true
		add_event("task_completed", {target_count = #targets})
	end
	local agent_states = {}
	for _, connected in ipairs(minetest.get_connected_players()) do
		local name = connected:get_player_name()
		if name == "agent0" or cooperative and name == "agent1"
				or scenario_mode and name:match("^agent%d+$") then
			local agent_eye = eye_position(connected)
			local agent_look = connected:get_look_dir()
			local eye_node = minetest.get_node(vector.round(agent_eye)).name
			local eye_def = minetest.registered_nodes[eye_node]
			local exported_targets = target_records(connected)
			local slot_1_item = sync_place_and_mine_tool(connected, exported_targets)
			agent_states[name] = {
				targets = exported_targets,
				hotbar_slot_1_item = slot_1_item,
                render_pose = pose_stability.snapshot(connected),
				crosshair = first_node_on_ray(agent_eye,
					vector.add(agent_eye, vector.multiply(agent_look, 6.0))),
				player_pos = connected:get_pos(),
				breath = connected:get_breath(),
				underwater = eye_def ~= nil and eye_def.liquidtype ~= nil
					and eye_def.liquidtype ~= "none",
			}
		end
	end
	local payload = {schema_version = "miworld-task-state-v1", task = task,
		navigation_passable_ids = navigation_passable_ids,
		navigation_support_ids = task.episode_type == "voxel_explore" and navigation_support_ids or nil,
		iron_shovel_diggable_ids = iron_shovel_diggable_ids,
		status = completed and "success" or (initialized and "running" or "initializing"),
		remaining = remaining, completed = #targets - remaining, targets = target_records(player),
		crosshair = crosshair, player_pos = player:get_pos(), events = events, elapsed = elapsed,
		site_search_active = site_search_active, site_search_attempt = site_search_attempt,
		active_component = component_record(active_component), origin = origin, hotbar_palette = palette,
		scaffold_positions = scaffold_records(), agents = agent_states}
	minetest.safe_file_write(state_path, minetest.write_json(payload, true))
end

local site_search_offsets = {
	{x=0,z=0}, {x=96,z=0}, {x=-96,z=0}, {x=0,z=96}, {x=0,z=-96},
}
local site_search_base = nil
local waiting_for_agents_logged = false

local function all_expected_agents_connected()
	for index = 0, agent_count - 1 do
		if not minetest.get_player_by_name("agent" .. index) then return false end
	end
	return true
end

local continue_site_search
continue_site_search = function(player)
	if initialized or not player or not player:is_player() then
		site_search_active = false
		return
	end
	if not all_expected_agents_connected() then
		if not waiting_for_agents_logged then
			waiting_for_agents_logged = true
			add_event("waiting_for_agents", {expected = agent_count,
				connected = #minetest.get_connected_players()})
			write_state(player)
		end
		minetest.after(0.5, function() continue_site_search(player) end)
		return
	end
	waiting_for_agents_logged = false
	site_search_attempt = site_search_attempt + 1
	local offset = site_search_offsets[site_search_attempt]
	if not offset then
		site_search_active = false
		add_event("task_failed", {reason = "no_usable_natural_site",
			search_radius = 40, search_attempts = site_search_attempt - 1})
		write_state(player)
		return
	end
	local anchor = {x=site_search_base.x+offset.x, y=site_search_base.y,
		z=site_search_base.z+offset.z}
	add_event("site_search_started", {attempt=site_search_attempt,
		search_anchor=pos_record(anchor), search_radius=40})
	write_state(player)
	local emerge_min = vector.add(anchor,{x=-48,y=-40,z=-48})
	local emerge_max = vector.add(anchor,{x=48,y=64,z=48})
	if task.eval_benchmark == "solaris_compatible_v1"
			and (task.eval_background_variant == "native_village_distant"
				or task.eval_background_variant == "solaris_plains_village_distant") then
		local village_offset = task.solaris_village_offset
			or task.native_village_offset or {104, 0, 0}
		local village_center = {
			x=anchor.x+(tonumber(village_offset[1]) or 104),
			y=anchor.y+(tonumber(village_offset[2]) or 0),
			z=anchor.z+(tonumber(village_offset[3]) or 0),
		}
		-- The denser Solaris proxy extends farther along its main street than the
		-- legacy native settlement. Emerge the full footprint before placing it
		-- so no background write lands on an unloaded/ignore node.
		local village_margin = task.eval_background_variant
			== "solaris_plains_village_distant" and 64 or 48
		emerge_min = {
			x=math.min(emerge_min.x, village_center.x-village_margin),
			y=math.min(emerge_min.y, village_center.y-40),
			z=math.min(emerge_min.z, village_center.z-village_margin),
		}
		emerge_max = {
			x=math.max(emerge_max.x, village_center.x+village_margin),
			y=math.max(emerge_max.y, village_center.y+64),
			z=math.max(emerge_max.z, village_center.z+village_margin),
		}
	end
	minetest.emerge_area(emerge_min, emerge_max, function(_,_,remaining)
			if remaining ~= 0 or initialized or not player or not player:is_player() then return end
			local usable = setup(player, anchor)
			add_event("site_search_completed", {attempt=site_search_attempt,
				search_anchor=pos_record(anchor), usable=usable})
			if usable then
				site_search_active = false
				position_other_players()
				write_state(player)
			else
				minetest.after(0, function() continue_site_search(player) end)
			end
		end)
end

minetest.register_on_joinplayer(function(player)
	-- Fresh collection worlds otherwise show the same first-time advancement
	-- overlay whenever a builder digs stone. It is a dataset shortcut and can
	-- cover the interaction target for several recorded frames.
	if awards and awards.disable then awards.disable(player:get_player_name()) end
	if scenario_mode then
		-- Natural-site search can take several seconds. A provisional spawn on a
		-- cliff must not kill a client before the checked spawn is ready.
		player:set_armor_groups({immortal = 1})
		restore_scenario_hp(player, 20)
		player:set_physics_override({gravity = 0})
	end
		minetest.after(1.0, function()
		if not player or not player:is_player() then return end
			if player:get_player_name() == "agent0" and not initialized and not site_search_active then
				site_search_active = true
				local fixed = task.fixed_search_anchor
				if type(fixed) == "table" and tonumber(fixed.x)
						and tonumber(fixed.y) and tonumber(fixed.z) then
					site_search_base = {
						x = tonumber(fixed.x), y = tonumber(fixed.y), z = tonumber(fixed.z),
					}
				else
					site_search_base = vector.round(player:get_pos())
				end
				continue_site_search(player)
		elseif player:get_player_name() ~= "agent0" and initialized and origin then
			position_player(player)
		end
	end)
end)

-- Record combat deaths and leave the client on the death screen. A new episode
-- or an explicit Respawn action decides when play resumes; collection must not
-- silently replace the terminal state with a fresh life.
minetest.register_on_dieplayer(function(player)
	if not (scenario_mode and task.combat_enabled) then return end
	local dead_name = player:get_player_name()
	add_event("combat_actor_died", {actor = dead_name})
end)

-- The engine's default death dialog is a small grey Minetest formspec. Replace
-- its presentation with the layout used by Minecraft Java: a full-screen red
-- world tint, large title, death reason, score, and two wide buttons.  The
-- second button is deliberately visual-only because an automated collection
-- client must never disconnect in response to a continuing combat action.
local function death_reason_text(player, reason)
	local name = player:get_player_name()
	local kind = type(reason) == "table" and reason.type or nil
	if kind == "punch" and reason.object then
		local attacker = reason.object
		if attacker:is_player() then
			return name .. " was slain by " .. attacker:get_player_name()
		end
		return name .. " was slain"
	elseif kind == "fall" then
		return name .. " hit the ground too hard"
	elseif kind == "drown" then
		return name .. " drowned"
	elseif kind == "node_damage" then
		return name .. " died"
	end
	return name .. " was slain"
end

restore_death_hud = function(player)
	local name = player:get_player_name()
	local flags = death_hud_flags[name]
	if flags then
		player:hud_set_flags(flags)
		death_hud_flags[name] = nil
	end
	if death_overlay_ids[name] then
		player:hud_remove(death_overlay_ids[name])
		death_overlay_ids[name] = nil
	end
	if hb and hb.unhide_hudbar then
		for _, identifier in ipairs(death_visible_hudbars[name] or {}) do
			hb.unhide_hudbar(player, identifier)
		end
	end
	death_visible_hudbars[name] = nil
	core.close_formspec(name, "__builtin:death")
end

local function hide_death_hud(player)
	local name = player:get_player_name()
	if not death_overlay_ids[name] then
		death_overlay_ids[name] = player:hud_add({
			hud_elem_type = "image",
			position = {x = 0.5, y = 0.5},
			alignment = {x = 0, y = 0},
			scale = {x = -100, y = -100},
			text = "miworld_death_tint.png",
			z_index = 100,
		})
	end
	player:hud_set_flags({
		hotbar = false, healthbar = false, crosshair = false,
		wielditem = false, breathbar = false, minimap = false,
	})
	if hb and hb.get_hudbar_identifiers and hb.get_hudbar_state then
		death_visible_hudbars[name] = death_visible_hudbars[name] or {}
		for _, identifier in ipairs(hb.get_hudbar_identifiers()) do
			local state = hb.get_hudbar_state(player, identifier)
			if state and not state.hidden then
				table.insert(death_visible_hudbars[name], identifier)
				hb.hide_hudbar(player, identifier)
			end
		end
	end
end

minetest.register_on_respawnplayer(function(player)
	minetest.after(0, function()
		if player and player:is_player() then restore_death_hud(player) end
	end)
	return false
end)

core.show_death_screen = function(player, reason)
	local name = player:get_player_name()
	death_hud_flags[name] = death_hud_flags[name] or player:hud_get_flags()
	hide_death_hud(player)
	-- Other VoxeLibre death callbacks may refresh HUD bars later in the same
	-- server tick. Re-apply once after they have all completed.
	minetest.after(0, function()
		local dead_player = minetest.get_player_by_name(name)
		if dead_player and dead_player:get_hp() <= 0 then hide_death_hud(dead_player) end
	end)
	local cause = minetest.formspec_escape(death_reason_text(player, reason))
	local fs = {
		"formspec_version[4]",
		"size[12,7,true]",
		"no_prepend[]",
		"bgcolor[#A00000B0;true]",
		-- Hypertext sizes are pixels, while the element rectangles use formspec
		-- units. Keep every line comfortably inside its rectangle: overflowing
		-- hypertext is clipped and gains a scrollbar on the client.
		"hypertext[0,0.75;12,1.35;death_title;<global halign=center valign=middle>",
		"<style color=#FFFFFF size=44>You Died!</style>]",
		"hypertext[0,2.2;12,0.75;death_cause;<global halign=center valign=middle>",
		"<style color=#FFFFFF size=20>", cause, "</style>]",
		"hypertext[0,2.95;12,0.75;death_score;<global halign=center valign=middle>",
		"<style color=#FFFFFF size=20>Score: </style>",
		"<style color=#FFFF55 size=20>0</style>]",
		"style[btn_respawn;font_size=24;bgcolor=#777777;border=true]",
		"style[btn_title;font_size=24;bgcolor=#777777;border=true]",
		"button_exit[0.75,4.05;10.5,0.9;btn_respawn;Respawn]",
		"button[0.75,5.1;10.5,0.9;btn_title;Title Screen]",
	}
	core.show_formspec(name, "__builtin:death", table.concat(fs, ""))
end

local function active_target_for(pos, operation, actor)
	for _, record in ipairs(targets) do
		if (record.component_index == active_component or pipeline_dig_fill)
				and record.operation == operation and pipeline_record_ready(record)
				and actor_may_work(record, actor)
				-- register_on_dignode runs after the engine has replaced the
				-- node with air, so target_done(record) is already true inside
				-- the callback. Use the explicit completion bit for digs; place
				-- callbacks still need the material/state check.
				and ((operation == "dig" and not record.completed)
					or (operation ~= "dig" and not target_done(record)))
				and same_pos(pos_record(record.target), pos_record(pos)) then
			return record
		end
	end
	return nil
end

local function outside_protected_worksite(pos)
	local key = pos_key(pos_record(pos))
	if protected[key] or target_cells[key] then return false end
	-- Builders need a clear approach corridor around the complete footprint, not
	-- only at exact target cells.  A roaming placement one block above or beside
	-- a future dig target can block the teacher even though that cell is not a
	-- target itself.  Keep edits natural, but move them beyond this local halo.
	if origin and scenario_has_builder() then
		local min_x, max_x, min_z, max_z = task_horizontal_bounds()
		local padding = 2
		if pos.x >= origin.x + min_x - padding
				and pos.x <= origin.x + max_x + padding
				and pos.z >= origin.z + min_z - padding
				and pos.z <= origin.z + max_z + padding then
			return false
		end
	end
	if arena_minp and arena_maxp and pos.x >= arena_minp.x and pos.x <= arena_maxp.x
			and pos.y >= arena_minp.y and pos.y <= arena_maxp.y
			and pos.z >= arena_minp.z and pos.z <= arena_maxp.z then
		return false
	end
	return true
end

local function roamer_edit_allowed(actor, pos)
	return scenario_mode and (task.agent_roles or {})[actor] == "roamer"
		and outside_protected_worksite(pos)
end

-- A normal placement must not materialize inside any player's collision box.
local function placement_overlaps_player(pos)
    for _, other in ipairs(minetest.get_connected_players()) do
        local p = other:get_pos()
        local box = other:get_properties().collisionbox or {-.3, 0, -.3, .3, 1.8, .3}
        if p and p.x + box[1] < pos.x + .499 and p.x + box[4] > pos.x - .499
            and p.y + box[2] < pos.y + .499 and p.y + box[5] > pos.y - .499
            and p.z + box[3] < pos.z + .499 and p.z + box[6] > pos.z - .499 then
            return other:get_player_name()
        end
    end
end

local function record_task_placement(pos, newnode, placer, oldnode)
	if placer and placer:is_player() then
        local def = minetest.registered_nodes[newnode.name] or {}
        local overlap = def.walkable ~= false and placement_overlaps_player(pos)
        if overlap then
            minetest.set_node(pos, {name = oldnode.name, param2 = oldnode.param2})
            add_event("placement_rejected", {position = pos_record(pos),
                actor = placer:get_player_name(), reason = "player_collision", blocked_by = overlap,
                old_node = oldnode.name, new_node = oldnode.name})
            return
        end
		local key = pos_key(pos)
		local target_record = active_target_for(pos, "place", placer:get_player_name())
		local target_material = target_record and target_record.material
			or (not controlled_multiplayer and task.operation ~= "mixed"
				and target_material_by_key[key])
		local roamer_edit = not target_material
			and roamer_edit_allowed(placer:get_player_name(), pos)
		local event_node = newnode.name
		if target_material and newnode.name ~= target_material then
			minetest.set_node(pos, {name = target_material})
			event_node = target_material
		end
		if target_material then
			placed_target_cells[key] = true
			if target_record then
				target_record.completed = true
				target_record.observed_material = event_node
				last_target_progress = elapsed
			end
		end
		local kind = "block_placed"
		if not target_material and not roamer_edit
				and not ((task.temporary_scaffold or {}).enabled) then
			minetest.set_node(pos, {name = oldnode.name})
			add_event("placement_rejected", {position = pos_record(pos), old_node = oldnode.name,
				new_node = oldnode.name, placed_node = newnode.name, actor = placer:get_player_name()})
			return
		end
		if not target_material and not roamer_edit then
			local actor = placer:get_player_name()
            -- Keep the actual clicked cell. Never move the block under the
            -- player or erase their previous support as a side effect.
            minetest.set_node(pos, {name = scaffold_material})
			event_node = scaffold_material
			scaffold_cells[key] = actor
			protected[key] = true
			kind = "scaffold_placed"
		end
		add_event(kind, {position = pos_record(pos), old_node = oldnode.name,
			new_node = event_node, placed_node = newnode.name, actor = placer:get_player_name(),
			component_id = target_record and component_record(target_record.component_index).component_id})
	end
end
minetest.register_on_placenode(record_task_placement)

-- VoxeLibre logs use rotate_axis, which calls set_node directly and omits
-- registered_on_placenodes. Record only a real before/after change caused by
-- that player's original on_place; never infer placement from a static node.
minetest.register_on_mods_loaded(function()
	local shovel_capabilities = ItemStack("mcl_tools:shovel_iron"):get_tool_capabilities()
	for name, def in pairs(minetest.registered_nodes) do
		if name ~= "ignore" and def.walkable == true and def.buildable_to ~= true
			and (not def.liquidtype or def.liquidtype == "none") and (def.damage_per_second or 0) <= 0 then
			navigation_support_ids[#navigation_support_ids+1] = minetest.get_content_id(name)
		end
		if name~="ignore" and def.walkable==false
			and (not def.liquidtype or def.liquidtype=="none") and (def.damage_per_second or 0)<=0 then
			navigation_passable_ids[#navigation_passable_ids+1]=minetest.get_content_id(name)
		end
		-- Export only full terrain-style nodes that the actual roamer slot-1 iron shovel
		-- can break. Plantlike nodes (including tall grass) stay excluded.
		if name ~= "ignore" and def.walkable ~= false
				and (not def.liquidtype or def.liquidtype == "none")
				and def.drawtype ~= "plantlike" and def.drawtype ~= "plantlike_rooted"
				and def.drawtype ~= "firelike" and def.drawtype ~= "airlike" then
			local params = minetest.get_dig_params(def.groups or {}, shovel_capabilities)
			if params and params.diggable and (not params.time or params.time <= 6.0) then
				local content_id = minetest.get_content_id(name)
				iron_shovel_diggable_ids[#iron_shovel_diggable_ids+1] = content_id
				iron_shovel_diggable_id_set[content_id] = true
			end
		end
	end
	if not mcl_util or not mcl_util.rotate_axis then return end
	for name, def in pairs(minetest.registered_nodes) do
		if def.on_place == mcl_util.rotate_axis then
			local original = def.on_place
			minetest.override_item(name, {on_place = function(stack, placer, pointed)
				if not pointed or pointed.type ~= "node" then return original(stack, placer, pointed) end
				local under = minetest.get_node(pointed.under)
				local udef = minetest.registered_nodes[under.name]
				local pos = udef and udef.buildable_to and pointed.under or pointed.above
				local before = minetest.get_node(pos)
				local result = original(stack, placer, pointed)
				local after = minetest.get_node(pos)
				if before.name ~= after.name and after.name == name then
					record_task_placement(pos, after, placer, before)
				end
				return result
			end})
		end
	end
end)

minetest.register_on_dignode(function(pos, oldnode, digger)
	if digger and digger:is_player() then
		local key = pos_key(pos)
		local kind = "block_dug"
		local target_record = active_target_for(pos, "dig", digger:get_player_name())
		if target_record then
			target_record.completed = true
			last_target_progress = elapsed
		end
		if not target_record and not scaffold_cells[key]
				and not roamer_edit_allowed(digger:get_player_name(), pos) then
			minetest.set_node(pos, {name = oldnode.name})
			add_event("dig_rejected", {position = pos_record(pos), old_node = oldnode.name,
				new_node = oldnode.name, actor = digger:get_player_name()})
			return
		end
		if scaffold_cells[key] then
			scaffold_cells[key] = nil
			protected[key] = nil
			kind = "scaffold_dug"
		end
		add_event(kind, {position = pos_record(pos), old_node = oldnode.name,
			new_node = "air", actor = digger:get_player_name(),
			component_id = target_record and component_record(target_record.component_index).component_id})
	end
end)

minetest.register_globalstep(function(dtime)
	server_tick = server_tick + 1
	elapsed = elapsed + dtime
	if minetest.settings:get_bool("voxel_obs", false) and get_voxel_data_cpp then
		for _, connected in ipairs(minetest.get_connected_players()) do
			get_voxel_data_cpp(connected:get_pos(), voxel_radius, connected:get_player_name())
		end
	end
	local player = task_player()
	if initialized and not native_mobs_started then schedule_native_mobs() end
	if initialized and elapsed - last_sanitize >= 0.5 then
		sanitize_arena()
		last_sanitize = elapsed
	end
	if player and elapsed - last_write >= 0.05 then write_state(player); last_write = elapsed end
end)
