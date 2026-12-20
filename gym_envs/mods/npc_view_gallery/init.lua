local frames_per_state = tonumber(
	minetest.settings:get("npc_view_gallery_frames_per_state") or "12"
)
local role = minetest.settings:get("npc_view_gallery_target_kind") or "npc_zombie"

-- The subject faces +Z. The observer visits front, back, left, and right.
local poses = {
	{x = -160, y = 17, z = -1, yaw = 180, pitch = 8},
	{x = -160, y = 17, z = -7, yaw = 0, pitch = 8},
	{x = -163, y = 17, z = -4, yaw = -90, pitch = 8},
	{x = -157, y = 17, z = -4, yaw = 90, pitch = 8},
}
local target_position = {x = -160, y = 17, z = -4}
local mask_modifier = "^[colorize:#ff00ff:255"
local role_visuals = {
	npc_villager = {
		mesh = "mobs_mc_villager.b3d",
		textures = {"mobs_mc_villager.png", "mobs_mc_villager.png"},
		mask_textures = {
			"mobs_mc_villager.png" .. mask_modifier,
			"mobs_mc_villager.png" .. mask_modifier,
		},
		stand_frame = 0,
	},
	npc_zombie = {
		mesh = "mobs_mc_zombie.b3d",
		textures = {"mobs_mc_empty.png", "mobs_mc_zombie.png"},
		mask_textures = {
			"mobs_mc_empty.png",
			"mobs_mc_zombie.png" .. mask_modifier,
		},
		stand_frame = 40,
	},
	npc_skeleton = {
		mesh = "mobs_mc_skeleton.b3d",
		-- The mesh has three material slots: armor, body, and bow. Keep the
		-- third slot explicit and transparent so the renderer cannot reuse the
		-- body texture on the hidden bow geometry.
		textures = {
			"mobs_mc_empty.png",
			"mobs_mc_skeleton.png",
			"mobs_mc_empty.png",
		},
		mask_textures = {
			"mobs_mc_empty.png",
			"mobs_mc_skeleton.png" .. mask_modifier,
			"mobs_mc_empty.png",
		},
		stand_frame = 0,
	},
}
local visual = assert(role_visuals[role], "unsupported gallery role: " .. role)
local elapsed_frames = 0
local subject

minetest.register_entity("npc_view_gallery:subject", {
	initial_properties = {
		physical = false,
		collide_with_objects = false,
		pointable = false,
		visual = "mesh",
		mesh = visual.mesh,
		textures = visual.textures,
		visual_size = {x = 1, y = 1},
		is_visible = true,
		static_save = false,
		nametag = "",
	},
	on_activate = function(self)
		self.object:set_armor_groups({immortal = 1})
	end,
})

local function stop_player(player)
	pcall(function()
		player:set_velocity({x = 0, y = 0, z = 0})
	end)
end

local platform_requested = false
local function prepare_platform()
	if platform_requested then
		return
	end
	platform_requested = true
	local p1 = {x = -172, y = 14, z = -16}
	local p2 = {x = -148, y = 25, z = 8}
	minetest.emerge_area(p1, p2, function(_, _, remaining, _)
		if remaining ~= 0 then
			return
		end
		for x = -170, -150 do
			for z = -14, 6 do
				minetest.set_node({x = x, y = 16, z = z}, {name = "mcl_core:dirt_with_grass"})
				for y = 17, 24 do
					minetest.set_node({x = x, y = y, z = z}, {name = "air"})
				end
			end
		end
	end)
end

minetest.register_globalstep(function()
	local observer = minetest.get_player_by_name("agent0")
	local spare = minetest.get_player_by_name("agent1")
	if not observer or not spare then
		return
	end
	prepare_platform()
	if not subject or not subject:get_pos() then
		subject = minetest.add_entity(target_position, "npc_view_gallery:subject")
		if not subject then
			return
		end
	end

	elapsed_frames = elapsed_frames + 1
	local phase = math.floor(elapsed_frames / frames_per_state)
	local pose_index = (math.floor(phase / 2) % #poses) + 1
	local target_visible = phase % 2 == 0
	local pose = poses[pose_index]

	observer:set_pos({x = pose.x, y = pose.y, z = pose.z})
	observer:set_physics_override({gravity = 0, speed = 0, jump = 0})
	observer:set_look_horizontal(math.rad(pose.yaw))
	observer:set_look_vertical(math.rad(pose.pitch))
	stop_player(observer)

	-- The second network client is only required by the multi-agent wrapper.
	-- Keep it outside the gallery so only the source mesh is rendered.
	spare:set_pos({x = -160, y = 80, z = -4})
	spare:set_physics_override({gravity = 0, speed = 0, jump = 0})
	spare:set_properties({
		is_visible = false,
		pointable = false,
		visual_size = {x = 0.001, y = 0.001},
		nametag = "",
	})
	stop_player(spare)

	subject:set_pos(target_position)
	subject:set_yaw(0)
	subject:set_velocity({x = 0, y = 0, z = 0})
	subject:set_properties({
		mesh = visual.mesh,
		textures = target_visible and visual.textures or visual.mask_textures,
		is_visible = true,
		shaded = target_visible,
		glow = target_visible and 0 or 14,
	})
	subject:set_animation(
		{x = visual.stand_frame, y = visual.stand_frame}, 0, 0, true
	)
end)
