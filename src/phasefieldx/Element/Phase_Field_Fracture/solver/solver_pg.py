r"""
Proximal Galerkin (PFF)
=======================

This module implements the proximal Galerkin solver for the phase-field fracture
problem presented in :footcite:t:`phase_field_lvpp_Castillon`.

.. footbibliography::

"""

# Libraries ############################################################
########################################################################
import os
import time
import dolfinx
import ufl
from petsc4py import PETSc
import dolfinx.fem.petsc
import ufl
from mpi4py import MPI

from phasefieldx.files import prepare_simulation, append_results_to_file
from phasefieldx.Logger.library_versions import set_logger, log_system_info, log_library_versions, log_end_analysis, log_model_information, log_header

from phasefieldx.Materials.elastic_isotropic import epsilon
from phasefieldx.Reactions import calculate_reaction_forces

from phasefieldx.Element.Phase_Field_Fracture.g_degradation_functions import dg, g
from phasefieldx.Element.Phase_Field_Fracture.split_energy_stress_tangent_functions import (psi_a, psi_b, sigma_a,
                                                                                            sigma_b)

from phasefieldx.Element.Phase_Field.geometric_crack import geometric_crack_function, geometric_crack_function_derivative, geometric_crack_coefficient
from phasefieldx.Element.Phase_Field.energy import calculate_crack_surface_energy
from phasefieldx.Element.Phase_Field_Fracture.energy import compute_total_energies
from phasefieldx.Element.Phase_Field_Fracture.solver.staggered_convergence import ConvergenceMonitor


from phasefieldx.files import prepare_simulation
from phasefieldx.errors_functions import eval_error_L2, eval_error_L2_normalized, eval_error_Linf
from phasefieldx.norms import norm_H1

import mpi4py
import basix.ufl
import dolfinx.fem.petsc
import numpy as np
    
def solve(Data,
          msh,
          final_time,
          V_u,
          V_Φ,
          V_ξ,
          bc_list_u=[],
          bc_list_phi=[],
          update_boundary_conditions=None,
          f_list_u=None,
          T_list_u=None,
          update_loading=None,
          ds_bound=None,
          dt=1.0,
          path=None,
          bcs_list_u_names=None,
          quadrature_degree=10,
          case='AT2',
          bound_type="Upper_Lower",
          irreversibility=True,
          alpha0=1.0,
          min_stagger_iter=2,
          max_stagger_iter=500,
          stagger_error_tol=1e-6,
          stagger_conv_criterion="Residual"):
    """
    Solve the phase-field fracture and fatigue problem.

    Parameters
    ----------
    Data : object
        An object containing the simulation parameters and settings.
    msh : dolfinx.mesh
        The computational mesh for the simulation.
    final_time : float
        The final simulation time.
    V_u : dolfinx.FunctionSpace
        The function space for the displacement field.
    V_phi : dolfinx.FunctionSpace
        The function space for the phase-field.
    bc_list_u : list of dolfinx.DirichletBC, optional
        List of Dirichlet boundary conditions for the displacement field.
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
            if bcs_list_u_names is None:
                bcs_list_u_names = [f"bc_u_{i}" for i in range(len(bc_list_u)-1)]
        else:
            if bcs_list_u_names is None:
                bcs_list_u_names = [f"bc_u_{i}" for i in range(len(bc_list_u))]

    q_el = basix.ufl.quadrature_element(
        msh.basix_cell(), value_shape=(), scheme="default", degree=quadrature_degree
    )

    Q = dolfinx.fem.functionspace(msh, q_el)
    # Formulation ##########################################################
    ########################################################################
    u = dolfinx.fem.Function(V_u, name="u")
    Φ = dolfinx.fem.Function(V_Φ, name="phi")
    ξ = dolfinx.fem.Function(V_ξ, name="xi")

    u_iter_stg = dolfinx.fem.Function(V_u, name="u_staggered")
    Φ_iter_stg = dolfinx.fem.Function(V_Φ, name="phi_staggered")
    ξ_iter_stg = dolfinx.fem.Function(V_ξ, name="psi_staggered")

    # Previous solution at time t = (t-1) 
    u_c = dolfinx.fem.Function(V_u, name="u_c")
    Φ_c = dolfinx.fem.Function(V_Φ, name="phi_c")
    ξ_c = dolfinx.fem.Function(V_ξ, name="xi_c")

    Φ_c_quadrature = dolfinx.fem.Function(Q)
    Φ_tmp = dolfinx.fem.Function(Q)  # Intermediate variable to store Φ_c in the loop

    δu = ufl.TestFunction(V_u)
    δΦ = ufl.TestFunction(V_Φ)
    δξ = ufl.TestFunction(V_ξ)

    du = ufl.TrialFunction(V_u)
    # dΦ = ufl.TrialFunction(V_Φ)
    # dξ = ufl.TrialFunction(V_ξ)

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


    dx = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": quadrature_degree})

    quadrature_points = Q.element.interpolation_points
    feasible_c = dolfinx.fem.Expression(Φ_conform_new, quadrature_points)

    # Displacement -----------------------------------------------------------
    F_u = ufl.inner((g(Φ, Data.degradation_function) + Data.k) *
                    sigma_a(u, Data) + sigma_b(u, Data), epsilon(δu)) * dx

    # For reaction forces calculation 
    F_u_form = dolfinx.fem.form(ufl.inner((g(Φ, Data.degradation_function) + Data.k) * sigma_a(u, Data) + sigma_b(u, Data), epsilon(δu)) * dx)
    J_u = ufl.derivative(F_u, u, du)
    J_u_form = dolfinx.fem.form(J_u)

    # External forces --------------------------------------------------------
    if T_list_u is not None:
        L = ufl.inner(T_list_u[0][0], δu) * T_list_u[0][1]
        for i in range(1, len(T_list_u)):
            L += ufl.inner(T_list_u[i][0], δu) * T_list_u[i][1]

        F_u -= L

    # Phase-field ------------------------------------------------------------
    c0 = geometric_crack_coefficient(case)
    F_Φ = dg(Φ, Data.degradation_function) * psi_a(u, Data) * δΦ * dx
    F_Φ += Data.Gc*(1.0/(c0*Data.l)*geometric_crack_function_derivative(Φ, case)*δΦ + Data.l * 2/c0*ufl.inner(ufl.grad(Φ), ufl.grad(δΦ)))*dx

    # Psi------------------------------------------------------------
    F_ξ = ufl.inner(Φ, δξ) * dx - ufl.inner(Φ_conform_new, δξ) * dx

    alpha = dolfinx.fem.Constant(msh, st(alpha0))
    # F_1 = alpha*F_u
    F_2 = alpha*F_Φ + ufl.inner(ξ-ξ_iter_lvpp, δΦ) * dx
    F_3 = F_ξ

    petsc_options_Φ_Ψ={
        "snes_linesearch_type": "none",
        "snes_atol": 1.0e-10,
        # "snes_rtol": 1.0e-8,
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    }

    solver_Φ_ξ = dolfinx.fem.petsc.NonlinearProblem(
        [F_2, F_3],
        [Φ, ξ],
        bcs=[],
        petsc_options=petsc_options_Φ_Ψ,
        petsc_options_prefix="problem_phi_psi_",
    )
    snes_Φ_ξ = solver_Φ_ξ.solver
    snes_Φ_ξ.setConvergenceHistory(reset=True)
    if rank == 0 and logger:
        logger.info(" SNES Settings Φ ξ:")
        for key, value in petsc_options_Φ_Ψ.items():
            logger.info(f"   {key}: {value}")

    # Solver for u ------------------------------------------------
    # -------------------------------------------------------------
    petsc_options_u={
        "snes_linesearch_type": "none",
        "snes_atol": 1.0e-10,
        # "snes_rtol": 1.0e-8,
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    }

    solver_u = dolfinx.fem.petsc.NonlinearProblem(
        F_u,
        u,
        bcs=bc_list_u,
        petsc_options=petsc_options_u,
        petsc_options_prefix="problem_u_",
    )
    snes_u = solver_u.solver
    snes_u.setConvergenceHistory(reset=True)
    
    if rank == 0 and logger:
        logger.info(" SNES Settings u:")
        for key, value in petsc_options_u.items():
            logger.info(f"   {key}: {value}")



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

        xdmf_u = dolfinx.io.XDMFFile(msh.comm, os.path.join(
            paraview_solution_folder_name_xdmf, "u.xdmf"), "w")
        xdmf_u.write_mesh(msh)

    if Data.save_solution_vtu:
        paraview_solution_folder_name_vtu = os.path.join(
            result_folder_name, "paraview-solutions_vtu")
        vtk_sol = dolfinx.io.VTKFile(msh.comm, os.path.join(
            paraview_solution_folder_name_vtu, "phasefieldx.pvd"), "w")
        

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
            bc_ux, bc_uy, bc_uz = update_boundary_conditions(bc_list_u, t)
        else:
            bc_ux, bc_uy, bc_uz = 0 ,0 ,0 
          
        if update_loading is not None:
            T_ux, T_uy, T_uz = update_loading(T_list_u, t)

        # Initialize Convergence Monitor
        monitor = ConvergenceMonitor(stagger_conv_criterion, stagger_error_tol, min_stagger_iter, logger=(logger if rank == 0 else None))


        stagger_iter = 0
        while stagger_iter < max_stagger_iter:
            stagger_iter += 1

            if rank == 0 and logger:
                logger.info(f" Stagger Iteration: {stagger_iter}")
                logger.info(f" -------------------------------- ")

            # Displacement --------------------------------------------
            if rank == 0 and logger:
                logger.info(f">>> Solving phase for dofs: u ")
                logger.info(f">>> ..........................")
            solver_u.solve()
            converged_u = solver_u.solver.getConvergedReason()
            u_iterations = solver_u.solver.getIterationNumber()
            
            residuals_u = snes_u.getConvergenceHistory()
            residual_norm_u = snes_u.getFunctionNorm()
            r0_u = residuals_u[0][0]      # initial residual
            error_L2_u = eval_error_L2_normalized(u, u_iter_stg, msh, dx=dx)
            error_Linf_u = eval_error_Linf(u, u_iter_stg, msh)

            if rank == 0 and logger:
                if converged_u <= 0:
                    logger.error(f"Solver did not converge, got {converged_u}.")
                    raise RuntimeError(f"Solver did not converge, got {converged_u}.")
                else:
                    logger.info(f" Newton iterations: {u_iterations}")
                    logger.info(f" Residual norm u: {residual_norm_u}")
                    logger.info(f" Initial residual norm u: {r0_u}")
                    logger.info(f" Converged reason {converged_u}.")
                    logger.info(f" Residual history u: {residuals_u}")
                    logger.info(f" Staggered L2 error in [u] direction: {error_L2_u}")
                    logger.info(f" Linf error in u direction:  {error_Linf_u}")
                    

            # Check Convergence U (Residual)
            if monitor.check_residual(stagger_iter, r0_u, "Displacement"):
                u.x.array[:] = u_iter_stg.x.array[:]
                break

            u_iter_stg.x.array[:] = u.x.array

            # Phase-field ---------------------------------------------
            # .........................................................
            if rank == 0 and logger:
                logger.info(f">>> Solving phase for dofs: Φ and ξ ")
                logger.info(f">>> ................................")

            alpha.value = alpha0
            norm_Φ = 1.0
            k = 1
            r = 2
            nfail = 0
            ξ_iter_lvpp.x.array[:] = 0.0
            Φ_iter_lvpp.x.array[:] = Φ_c.x.array[:]

            # LVPP iterations ----------------------------------------------
            while norm_Φ > 1e-8:
                if rank == 0 and logger:
                    logger.info(f"Attempting {k=} alpha={float(alpha)}")
                

                solver_Φ_ξ.solve()
                iterations_Φ_ξ = solver_Φ_ξ.solver.getIterationNumber()
                converged_Φ_ξ = solver_Φ_ξ.solver.getConvergedReason()
                if converged_Φ_ξ < 0:
                    nfail += 1
                    if nfail > NFAIL_MAX:
                        raise RuntimeError("Maximum number of failures reached")
                    
                    if rank == 0 and logger:
                        logger.warning(
                            f"Φ–ξ solver diverged (reason={converged_Φ_ξ}) at {k=}, "
                            f"alpha={float(alpha)}. Retrying with smaller alpha."
                        )

                    alpha.value /= r
                    continue

                norm_Φ = norm_H1(Φ - Φ_iter_lvpp, msh, dx)
                int_psi_psi_m1 =comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(ufl.inner(ξ-ξ_iter_lvpp, Φ) * dx)), op=MPI.SUM)
                if rank == 0 and logger:
                    logger.info(
                        f"Solved {k=} {iterations_Φ_ξ=} alpha={float(alpha)},"
                        f"||Φ_{k} - Φ_{k - 1}|| = {norm_Φ:.3e}")
                    logger.info(
                        f"int (Ψ-Ψ_iter_lvpp) Φ * dx = {int_psi_psi_m1}")
                    
                ξ_iter_lvpp.x.array[:] = ξ.x.array[:]
                Φ_iter_lvpp.x.array[:] = Φ.x.array[:]

                # Update alpha
                if iterations_Φ_ξ <= 4:
                    alpha.value *= r
                elif iterations_Φ_ξ >= 10:
                    alpha.value /= r
                            
                k += 1

            # -------------------------------------------------------------
            residuals_phi = snes_Φ_ξ.getConvergenceHistory()
            residual_norm_phi = snes_Φ_ξ.getFunctionNorm()
            r0_phi = residuals_phi[0][0]      # initial residual
            error_L2_phi = eval_error_L2_normalized(Φ, Φ_iter_stg, msh, dx=dx)
            error_L2_psi = eval_error_L2_normalized(ξ, ξ_iter_stg, msh, dx=dx)
            error_Linf_phi = eval_error_Linf(Φ, Φ_iter_stg, msh)
            error_Linf_psi = eval_error_Linf(ξ, ξ_iter_stg, msh)

            if rank == 0 and logger:
                if converged_Φ_ξ <= 0:
                    logger.error(f"Solver did not converge, got {converged_Φ_ξ}.")
                    raise RuntimeError(f"Solver did not converge, got {converged_Φ_ξ}.")
                else:
                    logger.info(f" Newton iterations: {iterations_Φ_ξ}")
                    logger.info(f" Residual norm [Φ, ξ]: {residual_norm_phi}")
                    logger.info(f" Initial residual norm [Φ, ξ]: {r0_phi}")
                    logger.info(f" Converged reason {converged_Φ_ξ}.")
                    logger.info(f" Residual history [Φ, ξ]: {residuals_phi}")
                    logger.info(f" Staggered L2 error in [Φ] direction: {error_L2_phi}")
                    logger.info(f" Staggered L2 error in [ξ] direction: {error_L2_psi}")
                    logger.info(f" Staggered Linf error in [Φ] direction: {error_Linf_phi}")
                    logger.info(f" Staggered Linf error in [ξ] direction: {error_Linf_psi}")
           
            # Check Convergence Φ (Residual)
            if monitor.check_residual(stagger_iter, r0_phi, "Phase-field"):
                Φ.x.array[:] = Φ_iter_stg.x.array[:]
                ξ.x.array[:] = ξ_iter_stg.x.array[:]
                break

            # Check Convergence (L2)
            if monitor.check_l2(stagger_iter, error_L2_u, error_L2_phi):
                break

            # Check Convergence (Linf)
            if monitor.check_linf(stagger_iter, error_Linf_u, error_Linf_phi):
                break

            Φ_iter_stg.x.array[:] = Φ.x.array
            ξ_iter_stg.x.array[:] = ξ.x.array

        # Update c_conform
        Φ_tmp.interpolate(feasible_c)
        Φ_c_quadrature.interpolate(Φ_tmp)

        # End of LVPP iterations
        Φ_c.x.array[:] = Φ.x.array
        ξ_c.x.array[:] = ξ.x.array
        u_c.x.array[:] = u.x.array


        # Save results
        ######################################################################
        if rank == 0 and logger:
            logger.info(f"\n\n Saving results: ")

            # conv ---------------------------------------------------------------
            append_results_to_file(os.path.join(result_folder_name, "phasefieldx.conv"),
                                '#step\tstagger\titerPhi\titerU\talpha\tk\tL2Phi\tL2u\tRes0Phi\tRes0u', 
                                step, stagger_iter, iterations_Φ_ξ, u_iterations, float(alpha), k, error_L2_phi, error_L2_u, r0_phi, r0_u)


            # Degree of freedom --------------------------------------------------
            append_results_to_file(os.path.join(result_folder_name, "top.dof"),
                                '#step\tUx\tUy\tUz\tphi', step, bc_ux, bc_uy, bc_uz, 0.0)

        # Reaction -----------------------------------------------------------
        if comm.Get_size() == 1: # Only available for single process
            for i in range(0, len(bc_list_u)):
                R = calculate_reaction_forces(J_u_form, F_u_form, [bc_list_u[i]], u, V_u, msh.topology.dim)
                append_results_to_file(os.path.join(
                    result_folder_name, bcs_list_u_names[i] + ".reaction"), '#step\tRx\tRy\tRz', step, R[0], R[1], R[2])

        # Energy -------------------------------------------------------------
        E, PSI_a, PSI_b = compute_total_energies(u, Φ, Data, comm, dx=dx)
        gamma, gamma_phi, gamma_gradphi = calculate_crack_surface_energy(Φ, Data.l, comm, case, dx)


        W_phi = Data.Gc * gamma_phi
        W_gradphi = Data.Gc * gamma_gradphi


        W = W_phi + W_gradphi

        EplusW = E + W

        # Only rank 0 writes energy results
        if rank == 0:
            header = '#step\tEplusW\tE\tW\tW_phi\tW_gradphi\tgamma\tgamma_phi\tgamma_gradphi\tPSI_a\tPSI_b'
            append_results_to_file(os.path.join(result_folder_name, "total.energy"), header, step, EplusW,
                                E, W, W_phi, W_gradphi, gamma, gamma_phi, gamma_gradphi, PSI_a, PSI_b)

        # Paraview -----------------------------------------------------------
        if Data.save_solution_xdmf:
            xdmf_phi.write_function(Φ, step)
            xdmf_u.write_function(u, step)

        if Data.save_solution_vtu:
            vtk_sol.write_function([Φ, u, ξ], step)

        t += dt
        step += 1

    if Data.save_solution_xdmf:
        xdmf_phi.close()
        xdmf_u.close()

    if Data.save_solution_vtu:
        vtk_sol.close()

    if rank == 0:
        end = time.perf_counter()
        if logger:
            log_end_analysis(logger, end - start)
