r""""
Proximal Galerkin (CSDF)
========================

"""

# Libraries ############################################################
########################################################################
import os
import time
import dolfinx
import ufl
import dolfinx.fem.petsc
import basix.ufl

from phasefieldx.files import prepare_simulation, append_results_to_file
from phasefieldx.Logger.library_versions import set_logger, log_system_info, log_library_versions, log_end_analysis, log_model_information, log_header

from phasefieldx.Element.Phase_Field.geometric_crack import geometric_crack_function, geometric_crack_function_derivative, geometric_crack_coefficient
from phasefieldx.Element.Phase_Field.energy import calculate_crack_surface_energy
from phasefieldx.files import prepare_simulation
from phasefieldx.norms import norm_H1, norm_L2


def solve(Data,
          msh,
          final_time,
          V_Φ,
          V_ξ,
          bc_list_phi=[],
          update_boundary_conditions=None,
          update_loading=None,
          dt=1.0,
          path=None,
          bcs_list_phi_names=None,
          quadrature_degree=10,
          case='AT2',
          bound_type="Upper_Lower",
          irreversibility=True,
          beta0=1.0,
          V_gradient_Φ=None,
          V_gradient_Φ_quadrature=None,
          update_beta=True,
          save_t0_pg_iter=False):
    """
    Solve the phase-field problem.

    Parameters
    ----------
    Data : object
        An object containing the simulation parameters and settings.
    msh : dolfinx.mesh
        The computational mesh for the simulation.
    final_time : float
        The final simulation time.
    V_Φ : dolfinx.FunctionSpace
        The function space for the phase-field.
    V_ξ : dolfinx.FunctionSpace
        The function space for the xi field.
    bc_list_phi : list of dolfinx.DirichletBC, optional
        List of Dirichlet boundary conditions for the phase-field.
    update_boundary_conditions : callable, optional
        A function to update boundary conditions dynamically.
    f_list_u : list, optional
        List of body forces.
    T_list_u : list of tuple, optional
        List of tuples containing traction forces and corresponding measures.
    update_loading : callable, optional
        A function to update loading conditions dynamically.
    ds_bound : numpy.ndarray, optional
        Array of boundary measures for calculating reaction forces.
    dt : float, optional
        Time step size.
    path : str, optional
        Directory path for saving simulation results. Defaults to current working directory.

    Returns
    -------
    None
    """
    # Get MPI communicator info
    comm = msh.comm
    rank = comm.Get_rank()
    fdim = msh.topology.dim - 1 # Dimension of the mesh facets

    if path is None:
        path = os.getcwd()
    
    st = dolfinx.default_scalar_type
    # Common #############################################################
    ######################################################################
    result_folder_name = Data.results_folder_name

    if rank == 0:
        prepare_simulation(path, result_folder_name)
        logger = set_logger(result_folder_name)
        log_header(logger)
        log_system_info(logger)  # log system information
        log_library_versions(logger)  # log Library versions
        Data.save_log_info(logger)  # log Simulation input data
        Data.save_parameters_to_csv(os.path.join(result_folder_name, "parameters.input"))
        log_model_information(msh, logger)
    else:
        logger = None

    # Synchronize all processes
    comm.Barrier()

    if rank == 0:
        dolfinx.cpp.log.set_output_file(
            os.path.join(result_folder_name, "dolfinx.log"))
        if bc_list_phi !=[]:
            if bcs_list_phi_names is None:
                bcs_list_phi_names = [f"bc_phi_{i}" for i in range(len(bc_list_phi)-1)]
        else:
            if bcs_list_phi_names is None:
                bcs_list_phi_names = [f"bc_phi_{i}" for i in range(len(bc_list_phi))]

    q_el = basix.ufl.quadrature_element(
        msh.basix_cell(), value_shape=(), scheme="default", degree=quadrature_degree
    )

    Q = dolfinx.fem.functionspace(msh, q_el)
    # Formulation ##########################################################
    ########################################################################
    Φ = dolfinx.fem.Function(V_Φ, name="phi")
    ξ = dolfinx.fem.Function(V_ξ, name="xi")

    # Previous solution at time t = (t-1) 
    Φ_c = dolfinx.fem.Function(V_Φ, name="phi_c")
    ξ_c = dolfinx.fem.Function(V_ξ, name="xi_c")

    Φ_c_quadrature = dolfinx.fem.Function(Q)
    Φ_tmp = dolfinx.fem.Function(Q)  # Intermediate variable to store Φ_c in the loop

    δΦ = ufl.TestFunction(V_Φ)
    δξ = ufl.TestFunction(V_ξ)
    dΦ = ufl.TrialFunction(V_Φ)
    dξ = ufl.TrialFunction(V_ξ)

    # For iteration inside the LVPP -------------------------
    Φ_iter_lvpp = dolfinx.fem.Function(V_Φ)
    ξ_iter_lvpp = dolfinx.fem.Function(V_ξ)


    # Phi Conform ##########################################################
    ########################################################################
    Φ_min = 0.0
    Φ_max = 1.0

    if bound_type == "Upper_Lower":
        # Enforce Φ_min <= Φ <= Φ_max
        if irreversibility:
            # Enforce irreversibility: Φ >= Φ_prev
            Φ_conform_new = (Φ_c_quadrature + Φ_max * ufl.exp(ξ)) / (1 + ufl.exp(ξ))
        else:
            Φ_conform_new = (Φ_min + Φ_max * ufl.exp(ξ)) / (1 + ufl.exp(ξ))
      
    elif bound_type == "Lower":
        # Enforce Φ_min <= Φ
        if irreversibility:
            # Enforce irreversibility: Φ >= Φ_prev
            Φ_conform_new = (Φ_c_quadrature) + ufl.exp(ξ)
        else:
            Φ_conform_new = (Φ_min) + ufl.exp(ξ)

    elif bound_type == "Upper":
        # Enforce Φ <= Φ_max
        Φ_conform_new = Φ_max - ufl.exp(-ξ)


    quadrature_points = Q.element.interpolation_points
    feasible_c = dolfinx.fem.Expression(Φ_conform_new, quadrature_points)

    dx = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": quadrature_degree})

    # Phase-field ------------------------------------------------------------
    c0 = geometric_crack_coefficient(case)
    F_Φ = (1.0/(c0*Data.l)*geometric_crack_function_derivative(Φ, case)*δΦ + Data.l * 2/c0*ufl.inner(ufl.grad(Φ), ufl.grad(δΦ)))*dx

    # Psi------------------------------------------------------------
    F_ξ = ufl.inner(Φ, δξ) * dx - ufl.inner(Φ_conform_new, δξ) * dx
    
    # Blocked LVPP formulation #############################################
    ########################################################################
    beta = dolfinx.fem.Constant(msh, st(beta0))
    F_2 = beta*F_Φ + ufl.inner(ξ-ξ_iter_lvpp, δΦ) * dx
    F_3 = F_ξ

    J_blocked_F2_F3 = [[ufl.derivative(F_2, Φ, dΦ), ufl.derivative(F_2, ξ, dξ)],
                       [ufl.derivative(F_3, Φ, dΦ), ufl.derivative(F_3, ξ, dξ)],
                      ]
    
    petsc_options_Φ_ξ = {
        "snes_type": "newtonls",
        "snes_linesearch_type": "none",
        "snes_max_it": 10000,
        "snes_atol": 1.0e-6,
        "snes_rtol": 1.0e-8,
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    }
   
    solver_Φ_ξ = dolfinx.fem.petsc.NonlinearProblem(
        [F_2, F_3],
        [Φ, ξ],
        bcs=bc_list_phi,
        J=J_blocked_F2_F3,
        petsc_options=petsc_options_Φ_ξ,
        petsc_options_prefix="problem_phi_xi_",
    )
    snes_Φ_ξ = solver_Φ_ξ.solver
    snes_Φ_ξ.setConvergenceHistory(reset=True)

    # Solve ################################################################
    ########################################################################
    start = time.perf_counter()
    
    logger.info(f" start time: {start}")

    # Paraview ------------------------
    if Data.save_solution_xdmf:
        paraview_solution_folder_name_xdmf = os.path.join(
            result_folder_name, "paraview-solutions_xdmf")
        xdmf_phi = dolfinx.io.XDMFFile(msh.comm, os.path.join(
            paraview_solution_folder_name_xdmf, "phi.xdmf"), "w")
        xdmf_phi.write_mesh(msh)

        xdmf_psi = dolfinx.io.XDMFFile(msh.comm, os.path.join(
            paraview_solution_folder_name_xdmf, "psi.xdmf"), "w")
        xdmf_psi.write_mesh(msh)

    quadrature_output_space = dolfinx.fem.functionspace(msh, ("DG", quadrature_degree))
    Φ_quadrature = dolfinx.fem.Function(quadrature_output_space, name="phi")

    if V_gradient_Φ is not None:
        gradient_Φ = dolfinx.fem.Function(V_gradient_Φ, name="gradient_phi")
        # gradient_quadrature_output_space = dolfinx.fem.functionspace(msh, ("DG", quadrature_degree))
    if V_gradient_Φ_quadrature is not None:
        gradient_Φ_quadrature = dolfinx.fem.Function(V_gradient_Φ_quadrature, name="gradient_phi")

    
    if Data.save_solution_vtu:
        paraview_solution_folder_name_vtu = os.path.join(
            result_folder_name, "paraview-solutions_vtu")
        paraview_solution_folder_name_vtu_quadrature = os.path.join(
            result_folder_name, "paraview-solutions_vtu_quadrature")
        # Create directory only on rank 0
        if rank == 0:
            os.makedirs(paraview_solution_folder_name_vtu, exist_ok=True)
            os.makedirs(paraview_solution_folder_name_vtu_quadrature, exist_ok=True)
        
        comm.Barrier()  # Wait for directory creation
        
        vtk_sol = dolfinx.io.VTKFile(msh.comm, os.path.join(
            paraview_solution_folder_name_vtu, "phasefieldx.pvd"), "w")

        if save_t0_pg_iter:
            solution_folder_t0_pg_iter = os.path.join(
                result_folder_name, "t0_pg_iter")
            os.makedirs(solution_folder_t0_pg_iter, exist_ok=True)
            paraview_solution_folder_name_vtu_t0_pg_iter = os.path.join(
                solution_folder_t0_pg_iter, "paraview-solutions_vtu")
            os.makedirs(paraview_solution_folder_name_vtu_t0_pg_iter, exist_ok=True)
            vtk_sol_t0_pg_iter = dolfinx.io.VTKFile(msh.comm, os.path.join(
                paraview_solution_folder_name_vtu_t0_pg_iter, "phasefieldx.pvd"), "w")
        
        vtk_sol_quadrature = dolfinx.io.VTKFile(msh.comm, os.path.join(
            paraview_solution_folder_name_vtu_quadrature, "phasefieldx.pvd"), "w")
        

    logger.info(f" S t a r t i n g    A n a l y s i s ")
    logger.info(f" ---------------------------------- ")
    logger.info(f" ---------------------------------- ")
    NFAIL_MAX = 1000
    t = 0
    step = 0
    while t < final_time:
        logger.info(
            f"\n\nSolution at (pseudo) time = {t}, dt = {dt}, Step = {step} ")
        logger.info(
            f"===========================================================================")

        if update_boundary_conditions is not None:
            update_boundary_conditions(bc_list_phi, t)
  
        beta.value = beta0
        norm_Φ = 1.0
        # q_iter.interpolate(q)
        k = 1
        r = 2
        nfail = 0
        ξ_iter_lvpp.x.array[:] = 0.0
        Φ_iter_lvpp.x.array[:] = Φ_c.x.array[:]

        # LVPP iterations ----------------------------------------------
        while norm_Φ > 1e-6:
            if rank == 0 and logger:
                logger.info(f"Attempting {k=} alpha={float(beta)}")

            beta_save= float(beta)
            solver_Φ_ξ.solve()
            iterations_Φ_ξ = solver_Φ_ξ.solver.getIterationNumber()
            converged_Φ_ξ = solver_Φ_ξ.solver.getConvergedReason()
            
            norm_Φ = norm_H1(Φ - Φ_iter_lvpp, msh, dx)
            norm_Φ_H1 = norm_H1(Φ - Φ_iter_lvpp, msh, dx)
            norm_Φ_L2 = norm_L2(Φ - Φ_iter_lvpp, msh, dx)

            norm_ξ_H1 = norm_H1(ξ - ξ_iter_lvpp, msh, dx)
            norm_ξ_L2 = norm_L2(ξ - ξ_iter_lvpp, msh, dx)
                
            if rank == 0 and logger:
                logger.info(
                    f"Solved {k=} {iterations_Φ_ξ=} alpha={float(beta)},"
                    f"||Φ_{k} - Φ_{k - 1}|| = {norm_Φ:.3e}")
                
            ξ_iter_lvpp.x.array[:] = ξ.x.array[:]
            Φ_iter_lvpp.x.array[:] = Φ.x.array[:]

            if update_beta:
                # Update alpha
                if iterations_Φ_ξ <= 4:
                    beta.value *= r
                elif iterations_Φ_ξ >= 10:
                    beta.value /= r
    
            k += 1

            if save_t0_pg_iter:
                vtk_sol_t0_pg_iter.write_function([Φ, ξ], step)

                 # Save results
                ######################################################################
                if rank == 0 and logger:
                    logger.info(f"\n\n Saving results: ")
        
                    # conv ---------------------------------------------------------------
                    append_results_to_file(os.path.join(solution_folder_t0_pg_iter, "phasefieldx.conv"),
                                           '#step\tnewtoniter\tbeta\tk_iter',
                                            k-1, iterations_Φ_ξ, float(beta), k)
        
                # Energy -------------------------------------------------------------        
                gamma, gamma_phi, gamma_gradphi = calculate_crack_surface_energy(Φ, Data.l, comm, case, dx)
        
        
                # Only rank 0 writes energy results
                if rank == 0:
                    append_results_to_file(os.path.join(solution_folder_t0_pg_iter, "total.energy"),
                                    '#step\tgamma\tgamma_phi\tgamma_gradphi\tnorm_phi_H1\tnorm_phi_L2\tnorm_xi_H1\tnorm_xi_L2\tbeta', 
                                    k-1, 
                                    gamma, 
                                    gamma_phi, 
                                    gamma_gradphi,
                                    norm_Φ_H1,
                                    norm_Φ_L2,
                                    norm_ξ_H1,
                                    norm_ξ_L2,
                                    beta_save)


        # Update c_conform
        Φ_tmp.interpolate(feasible_c)
        Φ_c_quadrature.interpolate(Φ_tmp)

        # End of LVPP iterations
        Φ_c.x.array[:] = Φ.x.array
        ξ_c.x.array[:] = ξ.x.array

        # Save results
        ######################################################################
        if rank == 0 and logger:
            logger.info(f"\n\n Saving results: ")

            # conv ---------------------------------------------------------------
            append_results_to_file(os.path.join(result_folder_name, "phasefieldx.conv"),
                                   '#step\tnewtoniter\tbeta\tk_iter',
                                   step, iterations_Φ_ξ, float(beta), k)

        # Energy -------------------------------------------------------------        
        gamma, gamma_phi, gamma_gradphi = calculate_crack_surface_energy(Φ, Data.l, comm, case, dx)


        # Only rank 0 writes energy results
        if rank == 0:
            append_results_to_file(os.path.join(result_folder_name, "total.energy"),
                                    '#step\tgamma\tgamma_phi\tgamma_gradphi\tnorm_phi_H1\tnorm_phi_L2\tnorm_xi_H1\tnorm_xi_L2\tbeta', 
                                    step, 
                                    gamma, 
                                    gamma_phi, 
                                    gamma_gradphi,
                                    norm_Φ_H1,
                                    norm_Φ_L2,
                                    norm_ξ_H1,
                                    norm_ξ_L2,
                                    beta_save)

        gradient_phi_space = dolfinx.fem.functionspace(msh, ("DG", 1))
        gradient_phi = dolfinx.fem.Function(gradient_phi_space, name="gradphi")
        
        if fdim == 1:
            x_grad = ufl.inner(ufl.as_vector((1, 0)), ufl.grad(Φ))
            conforming_x_grad = ufl.inner(ufl.as_vector((1, 0)), ufl.grad(Φ_conform_new))
        elif fdim == 0:
            x_grad = ufl.grad(Φ)
            conforming_x_grad = ufl.grad(Φ_conform_new)
            
        gradient_expr = dolfinx.fem.Expression(x_grad, gradient_phi_space.element.interpolation_points)
        gradient_phi.interpolate(gradient_expr)


        conforming_gradient_phi_space = dolfinx.fem.functionspace(msh, ("DG", 1))
        conforming_gradient_phi = dolfinx.fem.Function(conforming_gradient_phi_space, name="gradphi")   
            
        # conforming_gradient_expr = dolfinx.fem.Expression(conforming_x_grad, conforming_gradient_phi_space.element.interpolation_points)
        # conforming_gradient_phi.interpolate(conforming_gradient_expr)

        # Paraview -----------------------------------------------------------
        # if Data.save_solution_xdmf:
        #     xdmf_phi.write_function(Φ, step)
        #     xdmf_psi.write_function(Ψ, step)

        # if Data.save_solution_vtu:
        #     vtk_sol.write_function([Φ, Ψ], step)


        if V_gradient_Φ is not None:
            # Compute gradient of Φ and save to gradient_Φ function
            gradient_expr = dolfinx.fem.Expression(ufl.grad(Φ), V_gradient_Φ.element.interpolation_points)
            gradient_Φ.interpolate(gradient_expr)

        if V_gradient_Φ_quadrature is not None:
            gradient_expr_quadrature = dolfinx.fem.Expression(ufl.grad(Φ), V_gradient_Φ_quadrature.element.interpolation_points)
            gradient_Φ_quadrature.interpolate(gradient_expr_quadrature)
            
        # Paraview -----------------------------------------------------------
        if Data.save_solution_xdmf:
            xdmf_phi.write_function(Φ, step)
            xdmf_phi.write_function(ξ, step)
            if V_gradient_Φ is not None:
                xdmf_phi.write_function(gradient_Φ, step)

        if Data.save_solution_vtu:
            Φ_quadrature.interpolate(dolfinx.fem.Expression(Φ, Φ_quadrature.function_space.element.interpolation_points))

            if V_gradient_Φ is not None:
                vtk_sol.write_function([Φ, ξ, gradient_Φ], step)
                
                # Q.element.interpolation_points
                # Φ_conform_out.interpolate(dolfinx.fem.Expression(Φ_conform_new, Q.element.interpolation_points))
                
                # gradient_Φ_quadrature.interpolate(dolfinx.fem.Expression(ufl.grad(Φ), V_gradient_Φ_quadrature.element.interpolation_points))
                if V_gradient_Φ_quadrature is not None:
                    vtk_sol_quadrature.write_function([Φ_quadrature, gradient_Φ_quadrature], step)
            
                # grad_Φ_conform_out.interpolate(dolfinx.fem.Expression(conforming_x_grad, grad_Φ_conform_out.function_space.element.interpolation_points))
                # vtk_sol_gradient_conform.write_function([grad_Φ_conform_out], step)
            else:
                vtk_sol.write_function([Φ, ξ], step)
                # gradient_Φ_quadrature.interpolate(dolfinx.fem.Expression(ufl.grad(Φ), V_gradient_Φ_quadrature.element.interpolation_points))
                vtk_sol_quadrature.write_function([Φ_quadrature], step)

        t += dt
        step += 1

    if Data.save_solution_xdmf:
        xdmf_phi.close()
        xdmf_psi.close()

    if Data.save_solution_vtu:
        vtk_sol.close()

    if rank == 0:
        end = time.perf_counter()
        if logger:
            log_end_analysis(logger, end - start)
