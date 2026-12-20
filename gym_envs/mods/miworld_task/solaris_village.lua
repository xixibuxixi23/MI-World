-- A lightweight, deterministic approximation of Minecraft Java 1.21 plains
-- villages for the Solaris-compatible evaluation background.  It deliberately
-- does not replace VoxeLibre's general village generator: callers opt in for
-- one distant presentation-only village through the evaluation task metadata.
--
-- Java villages grow from a meeting point through streets with houses attached
-- to jigsaw connectors.  Reproduce that visual grammar (branched paths, sparse
-- small oak/cobble buildings, farms, pens, and occasional empty connectors)
-- rather than VoxeLibre's legacy belltower-and-concentric-rings settlement.

local M = {}

local function registered(name, fallback)
	if minetest.registered_nodes[name] then return name end
	return fallback
end

local function make_context(center, offset, seed)
	local dx = tonumber(offset[1]) or 0
	local dz = tonumber(offset[3]) or 0
	local forward
	if math.abs(dx) >= math.abs(dz) then
		forward = {x=dx >= 0 and 1 or -1, z=0}
	else
		forward = {x=0, z=dz >= 0 and 1 or -1}
	end
	return {
		center={x=math.floor(center.x+.5), y=math.floor(center.y+.5),
			z=math.floor(center.z+.5)},
		forward=forward,
		side={x=-forward.z, z=forward.x},
		pr=PseudoRandom(math.floor(math.abs(tonumber(seed) or 0)) % 32768),
			nodes={
			air="air",
			grass=registered("mcl_core:dirt_with_grass", "mcl_core:dirt"),
			dirt="mcl_core:dirt",
			path=registered("mcl_core:grass_path", "mcl_core:dirt"),
			cobble="mcl_core:cobble",
			mossy=registered("mcl_core:mossycobble", "mcl_core:cobble"),
			planks="mcl_core:wood",
			light_planks=registered("mcl_core:birchwood", "mcl_core:wood"),
			log="mcl_core:tree",
			leaves=registered("mcl_core:leaves", "mcl_core:leaves_orphan"),
			glass=registered("mcl_core:glass", "air"),
			roof=registered("mcl_stairs:stair_wood", "mcl_core:wood"),
			fence=registered("mcl_fences:fence", "mcl_core:tree"),
			torch=registered("mcl_torches:torch", "air"),
			water=registered("mcl_core:water_source", "air"),
			soil=registered("mcl_farming:soil_wet", "mcl_core:dirt"),
			wheat=registered("mcl_farming:wheat_7", "air"),
			bell=registered("mcl_bells:bell", "air"),
			flowers={
				registered("mcl_flowers:poppy", "air"),
				registered("mcl_flowers:dandelion", "air"),
				registered("mcl_flowers:tulip_white", "air"),
				registered("mcl_flowers:tulip_red", "air"),
			},
		},
	}
end

local function world_pos(ctx, u, y, v)
	return {
		x=ctx.center.x + ctx.forward.x*u + ctx.side.x*v,
		y=ctx.center.y + y,
		z=ctx.center.z + ctx.forward.z*u + ctx.side.z*v,
	}
end

local function world_dir(ctx, du, dv)
	return {
		x=ctx.forward.x*du + ctx.side.x*dv,
		z=ctx.forward.z*du + ctx.side.z*dv,
	}
end

local function facedir(direction)
	if direction.z > 0 then return 0 end
	if direction.x > 0 then return 1 end
	if direction.z < 0 then return 2 end
	return 3
end

local function set_local(ctx, u, y, v, name, param2)
	minetest.set_node(world_pos(ctx, u, y, v), {
		name=name, param2=param2 or 0,
	})
end

local function fill_local(ctx, u1, u2, y1, y2, v1, v2, name)
	for u=math.min(u1,u2),math.max(u1,u2) do
		for v=math.min(v1,v2),math.max(v1,v2) do
			for y=math.min(y1,y2),math.max(y1,y2) do
				set_local(ctx,u,y,v,name)
			end
		end
	end
end

local function clear_local(ctx, u1, u2, v1, v2, height)
	fill_local(ctx,u1,u2,1,height,v1,v2,ctx.nodes.air)
end

local function road(ctx, u1, v1, u2, v2, half_width)
	half_width = half_width or 1
	if u1 == u2 then
		for v=math.min(v1,v2),math.max(v1,v2) do
			for du=-half_width,half_width do
				set_local(ctx,u1+du,0,v,ctx.nodes.path)
			end
		end
	elseif v1 == v2 then
		for u=math.min(u1,u2),math.max(u1,u2) do
			for dv=-half_width,half_width do
				set_local(ctx,u,0,v1+dv,ctx.nodes.path)
			end
		end
	end
end

local function bounds_for(spec, cu, cv, du, dv)
	local half_width = math.floor(spec.width/2)
	local half_depth = math.floor(spec.depth/2)
	if du ~= 0 then
		return cu-half_depth,cu+half_depth,cv-half_width,cv+half_width
	end
	return cu-half_width,cu+half_width,cv-half_depth,cv+half_depth
end

local function build_gable_roof(ctx, bounds, door_u, door_v, wall_height, rise_every)
	local u1,u2,v1,v2 = bounds[1],bounds[2],bounds[3],bounds[4]
	rise_every=rise_every or 1
	if door_u ~= 0 then
		local half=math.floor((v2-v1)/2)+1
		for step=0,half do
			local left=v1-1+step
			local right=v2+1-step
			local y=wall_height+1+math.floor(step/rise_every)
			local left_dir=world_dir(ctx,0,-1)
			local right_dir=world_dir(ctx,0,1)
			for u=u1-1,u2+1 do
				set_local(ctx,u,y,left,ctx.nodes.roof,facedir(left_dir))
				if right ~= left then
					set_local(ctx,u,y,right,ctx.nodes.roof,facedir(right_dir))
				end
			end
			-- Close the two triangular gable faces. Without these rows a house
			-- viewed head-on reads as a roof frame rather than a Java village home.
			for v=left+1,right-1 do
				set_local(ctx,u1,y,v,ctx.nodes.planks)
				set_local(ctx,u2,y,v,ctx.nodes.planks)
			end
		end
	else
		local half=math.floor((u2-u1)/2)+1
		for step=0,half do
			local left=u1-1+step
			local right=u2+1-step
			local y=wall_height+1+math.floor(step/rise_every)
			local left_dir=world_dir(ctx,-1,0)
			local right_dir=world_dir(ctx,1,0)
			for v=v1-1,v2+1 do
				set_local(ctx,left,y,v,ctx.nodes.roof,facedir(left_dir))
				if right ~= left then
					set_local(ctx,right,y,v,ctx.nodes.roof,facedir(right_dir))
				end
			end
			for u=left+1,right-1 do
				set_local(ctx,u,y,v1,ctx.nodes.planks)
				set_local(ctx,u,y,v2,ctx.nodes.planks)
			end
		end
	end
end

local function build_house(ctx, spec, cu, cv, door_u, door_v)
	local u1,u2,v1,v2=bounds_for(spec,cu,cv,door_u,door_v)
	local wall_height=spec.height or 4
	clear_local(ctx,u1-1,u2+1,v1-1,v2+1,wall_height+6)
	fill_local(ctx,u1,u2,0,0,v1,v2,ctx.nodes.cobble)

	local wall_material=ctx.nodes[spec.wall_material or "planks"] or ctx.nodes.planks
	for y=1,wall_height do
		for u=u1,u2 do
			for v=v1,v2 do
				if u==u1 or u==u2 or v==v1 or v==v2 then
					local corner=(u==u1 or u==u2) and (v==v1 or v==v2)
					local material=corner and ctx.nodes.log or wall_material
					if spec.stone_base and y==1 then material=ctx.nodes.cobble end
					if material==ctx.nodes.cobble and (u+v+y)%9==0 then
						material=ctx.nodes.mossy
					end
					set_local(ctx,u,y,v,material)
				end
			end
		end
	end

	local door_u_pos,door_v_pos=cu,cv
	if door_u > 0 then door_u_pos=u2
	elseif door_u < 0 then door_u_pos=u1
	elseif door_v > 0 then door_v_pos=v2
	else door_v_pos=v1 end
	set_local(ctx,door_u_pos,1,door_v_pos,ctx.nodes.air)
	set_local(ctx,door_u_pos,2,door_v_pos,ctx.nodes.air)
	set_local(ctx,door_u_pos+door_u,0,door_v_pos+door_v,ctx.nodes.path)

	-- Windows on both side walls and the rear keep the distant silhouettes
	-- recognizably Java-plains-like without relying on door node orientation.
	if door_u ~= 0 then
		set_local(ctx,cu,2,v1,ctx.nodes.glass)
		set_local(ctx,cu,2,v2,ctx.nodes.glass)
		set_local(ctx,door_u>0 and u1 or u2,2,cv,ctx.nodes.glass)
	else
		set_local(ctx,u1,2,cv,ctx.nodes.glass)
		set_local(ctx,u2,2,cv,ctx.nodes.glass)
		set_local(ctx,cu,2,door_v>0 and v1 or v2,ctx.nodes.glass)
	end

	build_gable_roof(ctx,{u1,u2,v1,v2},door_u,door_v,wall_height,
		spec.roof_rise_every or 2)
	return {u1=u1,u2=u2,v1=v1,v2=v2,height=wall_height+5}
end

local function build_low_tree(ctx, cu, cv)
	clear_local(ctx,cu-3,cu+3,cv-3,cv+3,6)
	set_local(ctx,cu,0,cv,ctx.nodes.grass)
	for y=1,3 do set_local(ctx,cu,y,cv,ctx.nodes.log) end
	for u=cu-3,cu+3 do
		for v=cv-3,cv+3 do
			if math.abs(u-cu)+math.abs(v-cv)<=4 then
				set_local(ctx,u,3,v,ctx.nodes.leaves)
			end
		end
	end
	for u=cu-2,cu+2 do for v=cv-2,cv+2 do
		set_local(ctx,u,4,v,ctx.nodes.leaves)
	end end
	for u=cu-1,cu+1 do for v=cv-1,cv+1 do
		set_local(ctx,u,5,v,ctx.nodes.leaves)
	end end
end

local function build_flower_bed(ctx, cu, cv)
	clear_local(ctx,cu-1,cu+1,cv-3,cv+3,2)
	local flower_index=1
	for u=cu-1,cu+1 do
		for v=cv-3,cv+3 do
			local edge=u==cu-1 or u==cu+1 or v==cv-3 or v==cv+3
			set_local(ctx,u,0,v,edge and ctx.nodes.log or ctx.nodes.dirt)
			if not edge then
				set_local(ctx,u,1,v,ctx.nodes.flowers[flower_index])
				flower_index=flower_index % #ctx.nodes.flowers + 1
			end
		end
	end
	-- One-block hedges give the garden the low green mass visible between
	-- Solaris' plains houses without turning it into another full-size tree.
	for v=cv-3,cv+3 do set_local(ctx,cu+2,1,v,ctx.nodes.leaves) end
end

local function build_farm(ctx, cu, cv)
	local u1,u2,v1,v2=cu-4,cu+4,cv-3,cv+3
	clear_local(ctx,u1,u2,v1,v2,3)
	for u=u1,u2 do
		for v=v1,v2 do
			local edge=u==u1 or u==u2 or v==v1 or v==v2
			if edge then
				set_local(ctx,u,0,v,ctx.nodes.log)
			elseif u==cu then
				set_local(ctx,u,0,v,ctx.nodes.water)
			else
				set_local(ctx,u,0,v,ctx.nodes.soil)
				if (u+v)%3 ~= 0 then set_local(ctx,u,1,v,ctx.nodes.wheat) end
			end
		end
	end
	return {u1=u1,u2=u2,v1=v1,v2=v2,height=2}
end

local function build_pen(ctx, cu, cv)
	local u1,u2,v1,v2=cu-4,cu+4,cv-3,cv+3
	clear_local(ctx,u1,u2,v1,v2,3)
	for u=u1,u2 do
		for v=v1,v2 do
			set_local(ctx,u,0,v,ctx.nodes.grass)
			if u==u1 or u==u2 or v==v1 or v==v2 then
				set_local(ctx,u,1,v,ctx.nodes.fence)
			end
		end
	end
	set_local(ctx,u1,1,cv,ctx.nodes.air)
	set_local(ctx,u1-1,0,cv,ctx.nodes.path)
	return {u1=u1,u2=u2,v1=v1,v2=v2,height=2}
end

local function build_well(ctx)
	for u=-4,4 do for v=-4,4 do
		if math.abs(u)<=2 or math.abs(v)<=2 then
			set_local(ctx,u,0,v,ctx.nodes.path)
		end
	end end
	for u=-2,2 do for v=-2,2 do
		local edge=math.abs(u)==2 or math.abs(v)==2
		set_local(ctx,u,0,v,edge and ctx.nodes.cobble or ctx.nodes.water)
	end end
	for _,corner in ipairs({{-2,-2},{-2,2},{2,-2},{2,2}}) do
		for y=1,3 do set_local(ctx,corner[1],y,corner[2],ctx.nodes.fence) end
	end
	fill_local(ctx,-3,3,4,4,-3,3,ctx.nodes.planks)
	set_local(ctx,0,3,0,ctx.nodes.bell)
end

local function build_lamp(ctx, u, v)
	set_local(ctx,u,0,v,ctx.nodes.cobble)
	for y=1,3 do set_local(ctx,u,y,v,ctx.nodes.fence) end
	set_local(ctx,u,4,v,ctx.nodes.torch)
end

local HOUSE_POOL = {
	{name="small_house",weight=18,width=9,depth=7,height=3},
	{name="medium_house",weight=8,width=11,depth=7,height=3,stone_base=true},
	{name="library",weight=4,width=11,depth=9,height=4,stone_base=true,
		wall_material="light_planks"},
	{name="smith",weight=3,width=13,depth=7,height=3,
		wall_material="cobble"},
	{name="temple",weight=2,width=9,depth=11,height=5,stone_base=true,
		roof_rise_every=2},
	{name="farm",weight=7},
	{name="animal_pen",weight=5},
	-- Java's plains house pool assigns 10/87 of its weight to an empty
	-- connector. Six against this proxy's 47 non-empty weight is comparable.
	{name="empty",weight=6},
}

local function weighted_pick(pr)
	local total=0
	for _,spec in ipairs(HOUSE_POOL) do total=total+spec.weight end
	local target=pr:next(1,total)
	for _,spec in ipairs(HOUSE_POOL) do
		target=target-spec.weight
		if target<=0 then return spec end
	end
	return HOUSE_POOL[1]
end

local SLOTS = {
	{u=-8,v=-48,du=1,dv=0},
	{u=8,v=-36,du=-1,dv=0}, {u=-8,v=-24,du=1,dv=0},
	{u=8,v=-18,du=-1,dv=0},
	{u=-8,v=-9,du=1,dv=0}, {u=8,v=7,du=-1,dv=0},
	{u=-8,v=20,du=1,dv=0}, {u=8,v=25,du=-1,dv=0},
	{u=-8,v=36,du=1,dv=0}, {u=8,v=48,du=-1,dv=0},
	{u=17,v=-32,du=-1,dv=0}, {u=-17,v=-16,du=1,dv=0},
	{u=18,v=0,du=-1,dv=0}, {u=-18,v=16,du=1,dv=0},
	{u=17,v=32,du=-1,dv=0},
}

function M.build(center, offset, seed)
	local ctx=make_context(center,offset,seed)
	-- One long street and five asymmetric branches read as a sparse jigsaw
	-- village from the task site, unlike a circular settlement footprint.
	road(ctx,0,-55,0,55,1)
	road(ctx,0,-32,15,-32,1)
	road(ctx,-15,-16,0,-16,1)
	road(ctx,0,0,16,0,1)
	road(ctx,-16,16,0,16,1)
	road(ctx,0,32,15,32,1)
	build_well(ctx)
	-- Place landscaping first. Any rare overlap is then resolved in favor of a
	-- selected jigsaw building, instead of a tree clipping through its wall.
	for _,pos in ipairs({
		{15,-44},{-15,-31},{15,-11},{-15,8},{15,20},{-15,43},
	}) do build_low_tree(ctx,pos[1],pos[2]) end
	for _,pos in ipairs({{5,-3},{-6,28},{6,42}}) do
		build_flower_bed(ctx,pos[1],pos[2])
	end

	local buildings={}
	local counts={meeting_point=1}
	for index,slot in ipairs(SLOTS) do
		local spec=weighted_pick(ctx.pr)
		-- Guarantee a readable low-rise skyline at both ends. The weighted
		-- empty element remains active for the other jigsaw connectors.
		if (index==1 or index==#SLOTS) and spec.name=="empty" then
			spec=HOUSE_POOL[1]
		end
		if spec.name~="empty" then
			local footprint
			if spec.name=="farm" then footprint=build_farm(ctx,slot.u,slot.v)
			elseif spec.name=="animal_pen" then footprint=build_pen(ctx,slot.u,slot.v)
			else footprint=build_house(ctx,spec,slot.u,slot.v,slot.du,slot.dv) end
			counts[spec.name]=(counts[spec.name] or 0)+1
			buildings[#buildings+1]={
				name=spec.name,
				position=world_pos(ctx,slot.u,0,slot.v),
				door_direction=world_dir(ctx,slot.du,slot.dv),
				footprint=footprint,
			}
		end
	end
	build_lamp(ctx,2,-10)
	build_lamp(ctx,-2,11)

	return {
		center=ctx.center,
		buildings=buildings,
		building_counts=counts,
		road_segments=6,
		decoration_counts={low_oak_tree=6,flower_bed=3},
		footprint={u_min=-24,u_max=24,v_min=-60,v_max=60,height=12},
		policy="solaris_java_plains_proxy_v3",
	}
end

return M
