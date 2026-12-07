# Geothermal doublet in rock1 of synthetic model 2 (GOLEM, thermal-hydraulic, 100 years)
#
# Setup
# - Model top at 3000 m depth: 10 degC + 30 K/km, hydrostatic initial pressure (gravity on).
# - Pressure fixed at top and bottom, side faces closed to flow; temperature fixed on all faces.
# - Injection well (250, 500, 625) and production well (850, 500, 640), both in rock1,
#   20 kg/s each, injection at 50 degC.
# - Rock1 sandstone (1e-13 m2); rock2/rock3 siltstone (1e-16 m2); rock4 and basement tight;
#   fault hydraulically neutral; wells are open-hole sections (1D elements).
#
# Mesh: Create Unstructured Explicit Mesh on model 2 (grid 100x40x40) with
#   mesh_size 80, tolerance 50, curve_mesh_size 5,
#   wells from engineering_objects/model_2_doublet_wells.csv,
#   linear well refinement SizeMin 10, SizeMax 80, DistMin 10, DistMax 150.
# Block ids: 1 basement, 2 rock1, 3 rock2, 4 rock3, 5 rock4, 6 fault, 7-8 wells.
# Other mesh settings can change the block numbering; adapt the block ids in [Materials] then.

[Mesh]
  [input_mesh]
    type = FileMeshGenerator
    file = ${GOLEM_MESH_FILE}
  []
  [boundary_sidesets]
    type = SideSetsFromNodeSetsGenerator
    input = input_mesh
  []
  [injection_node]
    type = ExtraNodesetGenerator
    input = boundary_sidesets
    coord = '250 500 625'
    use_closest_node = true
    new_boundary = injection_node
  []
[]

[Functions]
  [hydrostatic]
    type = ParsedFunction
    expression = '1000 * 9.81 * (4000 - z)'
  []
  [geotherm]
    type = ParsedFunction
    expression = '10 + 0.03 * (4000 - z)'
  []
[]

[Variables]
  [pore_pressure]
    order = FIRST
    family = LAGRANGE
    [InitialCondition]
      type = FunctionIC
      function = hydrostatic
    []
  []
  [temperature]
    order = FIRST
    family = LAGRANGE
    [InitialCondition]
      type = FunctionIC
      function = geotherm
    []
  []
[]

[GlobalParams]
  pore_pressure = pore_pressure
  temperature = temperature
  fluid_density_initial = 1000
  fluid_density_uo = fluid_density_constant
  fluid_viscosity_initial = 0.0003
  fluid_viscosity_uo = fluid_viscosity_constant
  fluid_heat_capacity_uo = fluid_heat_capacity_constant
  fluid_thermal_conductivity_uo = fluid_thermal_conductivity_constant
  scaling_uo = scaling
  supg_uo = supg
[]

[Kernels]
  [Darcy]
    type = GolemKernelH
    variable = pore_pressure
  []
  [H_storage]
    type = GolemKernelTimeH
    variable = pore_pressure
  []
  [T_storage]
    type = GolemKernelTimeTSUPG
    variable = temperature
  []
  [Fourier_diffusion]
    type = GolemKernelT
    variable = temperature
  []
  [T_advection]
    type = GolemKernelTHSUPG
    variable = temperature
  []
[]

[BCs]
  [pressure_bc]
    type = FunctionDirichletBC
    variable = pore_pressure
    boundary = 'top bottom'
    function = hydrostatic
  []
  [temperature_bc]
    type = FunctionDirichletBC
    variable = temperature
    boundary = 'top bottom front back left right'
    function = geotherm
  []
  [injection_temperature]
    type = DirichletBC
    variable = temperature
    boundary = injection_node
    value = 50
  []
[]

[Materials]
  [basement]
    type = GolemMaterialTHSUPG
    block = '1'
    gravity_acceleration = 9.81
    porosity_initial = 0.02
    porosity_uo = porosity_constant
    fluid_modulus = 2200000000.0
    permeability_type = isotropic
    permeability_initial = 1e-17
    permeability_uo = permeability_constant
    solid_density_uo = rho_basement
    solid_thermal_conductivity_uo = lambda_basement
    solid_heat_capacity_uo = cp_basement
  []
  [rock1]
    type = GolemMaterialTHSUPG
    block = '2'
    gravity_acceleration = 9.81
    porosity_initial = 0.18
    porosity_uo = porosity_constant
    fluid_modulus = 2200000000.0
    permeability_type = isotropic
    permeability_initial = 1e-13
    permeability_uo = permeability_constant
    solid_density_uo = rho_rock1
    solid_thermal_conductivity_uo = lambda_rock1
    solid_heat_capacity_uo = cp_rock1
  []
  [rock2]
    type = GolemMaterialTHSUPG
    block = '3'
    gravity_acceleration = 9.81
    porosity_initial = 0.08
    porosity_uo = porosity_constant
    fluid_modulus = 2200000000.0
    permeability_type = isotropic
    permeability_initial = 1e-16
    permeability_uo = permeability_constant
    solid_density_uo = rho_rock2
    solid_thermal_conductivity_uo = lambda_rock2
    solid_heat_capacity_uo = cp_rock2
  []
  [rock3]
    type = GolemMaterialTHSUPG
    block = '4'
    gravity_acceleration = 9.81
    porosity_initial = 0.08
    porosity_uo = porosity_constant
    fluid_modulus = 2200000000.0
    permeability_type = isotropic
    permeability_initial = 1e-16
    permeability_uo = permeability_constant
    solid_density_uo = rho_rock3
    solid_thermal_conductivity_uo = lambda_rock3
    solid_heat_capacity_uo = cp_rock3
  []
  [rock4]
    type = GolemMaterialTHSUPG
    block = '5'
    gravity_acceleration = 9.81
    porosity_initial = 0.05
    porosity_uo = porosity_constant
    fluid_modulus = 2200000000.0
    permeability_type = isotropic
    permeability_initial = 1e-17
    permeability_uo = permeability_constant
    solid_density_uo = rho_rock4
    solid_thermal_conductivity_uo = lambda_rock4
    solid_heat_capacity_uo = cp_rock4
  []
  [fault]
    type = GolemMaterialTHSUPG
    block = '6'
    material_type = FRAC
    gravity_acceleration = 9.81
    fracture_aperture_uo = fault_aperture
    porosity_initial = 0.05
    porosity_uo = porosity_constant
    fluid_modulus = 2200000000.0
    permeability_type = isotropic
    permeability_initial = 1e-17
    permeability_uo = permeability_constant
    solid_density_uo = rho_basement
    solid_thermal_conductivity_uo = lambda_basement
    solid_heat_capacity_uo = cp_basement
  []
  [wells]
    type = GolemMaterialTHSUPG
    block = '7 8'
    material_type = well
    gravity_acceleration = 9.81
    scaling_factor_initial = 0.1
    porosity_initial = 1.0
    porosity_uo = porosity_constant
    fluid_modulus = 2200000000.0
    permeability_initial = 1e-09
    permeability_uo = permeability_constant
  []
[]

[DiracKernels]
  [injection]
    type = GolemDiracKernelTH
    variable = pore_pressure
    source_point = '250 500 625'
    source_type = injection
    constant_rate = 20
    start_time = 0.0
    end_time = 3153600000
  []
  [production]
    type = GolemDiracKernelTH
    variable = pore_pressure
    source_point = '850 500 640'
    source_type = extraction
    constant_rate = 20
    start_time = 0.0
    end_time = 3153600000
  []
[]

[UserObjects]
  [scaling]
    type = GolemScaling
    characteristic_stress = 1
    characteristic_length = 1
    characteristic_time = 1
    characteristic_temperature = 1
    execute_on = INITIAL
  []
  [supg]
    type = GolemSUPG
    method = temporal
    execute_on = INITIAL
  []
  [fluid_density_constant]
    type = GolemFluidDensityConstant
    execute_on = INITIAL
  []
  [fluid_viscosity_constant]
    type = GolemFluidViscosityConstant
    execute_on = INITIAL
  []
  [porosity_constant]
    type = GolemPorosityConstant
    execute_on = INITIAL
  []
  [permeability_constant]
    type = GolemPermeabilityConstant
    execute_on = INITIAL
  []
  [fluid_heat_capacity_constant]
    type = GolemFluidHeatCapacityConstant
    value = 4200
    execute_on = INITIAL
  []
  [fluid_thermal_conductivity_constant]
    type = GolemFluidThermalConductivityConstant
    value = 0.65
    execute_on = INITIAL
  []
  [rho_basement]
    type = GolemSolidDensityConstant
    value = 2750.0
    execute_on = INITIAL
  []
  [lambda_basement]
    type = GolemSolidThermalConductivityConstant
    value = 3.0
    execute_on = INITIAL
  []
  [cp_basement]
    type = GolemSolidHeatCapacityConstant
    value = 800.0
    execute_on = INITIAL
  []
  [rho_rock1]
    type = GolemSolidDensityConstant
    value = 2650.0
    execute_on = INITIAL
  []
  [lambda_rock1]
    type = GolemSolidThermalConductivityConstant
    value = 2.6
    execute_on = INITIAL
  []
  [cp_rock1]
    type = GolemSolidHeatCapacityConstant
    value = 850.0
    execute_on = INITIAL
  []
  [rho_rock2]
    type = GolemSolidDensityConstant
    value = 2650.0
    execute_on = INITIAL
  []
  [lambda_rock2]
    type = GolemSolidThermalConductivityConstant
    value = 2.2
    execute_on = INITIAL
  []
  [cp_rock2]
    type = GolemSolidHeatCapacityConstant
    value = 880.0
    execute_on = INITIAL
  []
  [rho_rock3]
    type = GolemSolidDensityConstant
    value = 2650.0
    execute_on = INITIAL
  []
  [lambda_rock3]
    type = GolemSolidThermalConductivityConstant
    value = 2.2
    execute_on = INITIAL
  []
  [cp_rock3]
    type = GolemSolidHeatCapacityConstant
    value = 880.0
    execute_on = INITIAL
  []
  [rho_rock4]
    type = GolemSolidDensityConstant
    value = 2600.0
    execute_on = INITIAL
  []
  [lambda_rock4]
    type = GolemSolidThermalConductivityConstant
    value = 1.8
    execute_on = INITIAL
  []
  [cp_rock4]
    type = GolemSolidHeatCapacityConstant
    value = 900.0
    execute_on = INITIAL
  []
  [fault_aperture]
    type = GolemFractureApertureConstant
    value = 1.0
    execute_on = INITIAL
  []
[]

[Postprocessors]
  [T_production]
    type = PointValue
    point = '850 500 640'
    variable = temperature
    execute_on = 'INITIAL TIMESTEP_END'
  []
  [p_injection]
    type = PointValue
    point = '250 500 625'
    variable = pore_pressure
    execute_on = 'INITIAL TIMESTEP_END'
  []
  [p_production]
    type = PointValue
    point = '850 500 640'
    variable = pore_pressure
    execute_on = 'INITIAL TIMESTEP_END'
  []
[]

[Preconditioning]
  [fieldsplit]
    type = FSP
    full = true
    topsplit = HT
    [HT]
      splitting = 'H T'
      splitting_type = additive
      petsc_options_iname = '-ksp_type -ksp_rtol -ksp_max_it -snes_type -snes_linesearch_type -snes_atol -snes_rtol -snes_stol -snes_max_it'
      petsc_options_value = 'fgmres 1e-12 100 newtonls basic 1e-10 1e-4 0 1000'
    []
    [H]
      vars = pore_pressure
      petsc_options_iname = '-ksp_type -pc_type -pc_hypre_type'
      petsc_options_value = 'preonly hypre boomeramg'
    []
    [T]
      vars = temperature
      petsc_options_iname = '-ksp_type -pc_type -sub_pc_type -sub_pc_factor_levels -ksp_rtol -ksp_max_it'
      petsc_options_value = 'fgmres asm ilu 1 1e-4 500'
    []
  []
[]

[Executioner]
  type = Transient
  solve_type = NEWTON
  nl_rel_tol = 1e-06
  nl_abs_tol = 1e-07
  start_time = 0.0
  end_time = 3153600000
  automatic_scaling = true
  compute_scaling_once = false
  [TimeStepper]
    type = TimeSequenceStepper
    time_sequence = '1 86400 2592000 31536000 78840000 157680000 236520000 315360000 473040000 630720000 788400000 946080000 1103760000 1261440000 1419120000 1576800000 1734480000 1892160000 2049840000 2207520000 2365200000 2522880000 2680560000 2838240000 2995920000 3153600000'
  []
[]

[Outputs]
  print_linear_residuals = false
  perf_graph = true
  [exo]
    type = Exodus
    file_base = 'output/wbgeo'
    execute_on = 'INITIAL TIMESTEP_END'
  []
  [csv]
    type = CSV
  []
[]
