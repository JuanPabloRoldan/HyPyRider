import os
import warnings

import numpy as np
from stl import mesh


class SurfaceMeshAnalyzer:
    def __init__(self, file_path):
        """
        Loads a lower-surface STL mesh for pressure/force analysis.

        Parameters
        ----------
        file_path : str
            Path to the STL file containing the lower-surface mesh.
        """
        self.mesh = mesh.Mesh.from_file(file_path)
        self.cell_areas = None
        self.normal_vectors = None
        self.angles = None

    def calculate_cell_area(self):
        """
        Calculate the area of each cell in the lower surface mesh.
        """
        V0 = self.mesh.vectors[:, 0]  # First vertex of each triangle
        V1 = self.mesh.vectors[:, 1]  # Second vertex
        V2 = self.mesh.vectors[:, 2]  # Third vertex

        # Compute cross product of two edge vectors
        cross_product = np.cross(V1 - V0, V2 - V0)

        # Compute triangle area (magnitude of cross-product divided by 2)
        self.cell_areas = 0.5 * np.linalg.norm(cross_product, axis=1)

    def calculate_normal_vector(self):
        """
        Calculate the normal vector of each cell in the lower surface mesh,
        ensuring the y-component is always negative and normalizing the vectors.
        """
        V0 = self.mesh.vectors[:, 0]
        V1 = self.mesh.vectors[:, 1]
        V2 = self.mesh.vectors[:, 2]

        # Compute normal vectors using the right-hand rule
        normal_vectors = np.cross(V1 - V0, V2 - V0)

        # Identify normals with a positive y-component
        flip_mask = normal_vectors[:, 1] > 0

        # Negate incorrect normals
        normal_vectors[flip_mask] *= -1

        # Normalize the vectors (avoid division by zero)
        norms = np.linalg.norm(normal_vectors, axis=1)[:, np.newaxis]
        norms[norms == 0] = 1  # Prevent division by zero
        self.normal_vectors = normal_vectors / norms

    def calculate_angle_from_normal_vector(self, freestream_direction):
        """
        Calculate the angle from the normal vector to the free-stream direction.
        """
        if self.normal_vectors is None:
            self.calculate_normal_vector()

        freestream_direction = np.array(freestream_direction)  # Ensure it's a NumPy array
        freestream_direction = freestream_direction.astype(np.float64)  # Convert to float
        freestream_direction /= np.linalg.norm(freestream_direction)  # Normalize

        # Compute dot product row-wise
        freestream_direction *= -1  # Flip direction
        dot_products = np.einsum('ij,j->i', self.normal_vectors, freestream_direction)

        # Compute angles using arccos
        angles = np.arccos(np.clip(dot_products, -1.0, 1.0))
        angles = np.radians(90) - angles

        return angles

    def analyze_mesh(self, freestream_direction):
        """
        Computes cell areas, normal vectors, and angles for a given freestream direction.
        """
        self.calculate_cell_area()
        self.calculate_normal_vector()
        self.angles = self.calculate_angle_from_normal_vector(freestream_direction)

    def calculate_ray_angles(self, cone_vertex=(0.0, 0.0, 0.0)):
        """
        Angle (radians) between the +x cone axis and the ray from the cone
        vertex to each cell centre. This, not the slope of the cell, is the
        coordinate the Taylor-Maccoll solution depends on.
        """
        dx, dy, dz = (self.mesh.vectors.mean(axis=1) - np.asarray(cone_vertex, dtype=float)).T
        return np.arctan2(np.hypot(dy, dz), dx)

    def calculate_exact_pressure_coefficients_cell(self, TM_tabulation, stag_properties, p_inf, q_inf,
                                                   cone_vertex=(0.0, 0.0, 0.0)):
        """
        Pressure, lift and drag coefficients per cell from the Taylor-Maccoll solution.

        Parameters
        ----------
        TM_tabulation : pd.DataFrame
            Output of ConicalFlowAnalyzer.tabulate_tm_shock_to_cone().
        stag_properties : dict
            Post-shock stagnation properties; only "P0" is read.
        p_inf, q_inf : float
            Freestream static and dynamic pressure, in the units of P0.
        cone_vertex : sequence of float
            Vertex of the generating cone in mesh coordinates.
        """
        if self.angles is None:
            raise ValueError("Angles have not been computed. Run analyze_mesh() first.")

        theta_ref = TM_tabulation["Theta (radians)"].values
        self.ray_angles = self.calculate_ray_angles(cone_vertex)

        # The solution exists only between the cone and the shock. np.interp
        # holds the end value outside it rather than extrapolating.
        outside = np.count_nonzero((self.ray_angles < theta_ref[0]) | (self.ray_angles > theta_ref[-1]))
        if outside:
            warnings.warn(f"{outside} of {len(self.ray_angles)} cells lie outside the conical flow field; "
                          "they were given the value at its nearest boundary", stacklevel=2)

        def lookup(column):
            return np.interp(self.ray_angles, theta_ref, TM_tabulation[column].values)

        self.cell_mach = lookup("Mach")
        cell_P_P0 = lookup("P/P0")
        self.cell_T_T0 = lookup("T/T0")
        self.cell_rho_rho0 = lookup("rho/rho0")

        # Look into stag_properties to get stagnation pressure (P0)
        P0 = stag_properties["P0"]

        # Find pressure per cell
        cell_P_exact = P0 * cell_P_P0
        self.cell_Cp_exact = (cell_P_exact-p_inf)/(q_inf)
        self.cell_Cl_exact = self.cell_Cp_exact * np.sin(np.radians(90) - self.angles)
        self.cell_Cd_exact = self.cell_Cp_exact * np.cos(np.radians(90) - self.angles)


    def calculate_newtonian_pressure_coefficients_cell(self):
        """
        Use modified newtonian theory to calculate the pressure distribution given the angle of a unit normal

        Parameters
        ----------
        Returns
            None.
        """

        self.cell_Cp_newtonian = 2 * np.sin(self.angles)**2
        self.cell_Cd_newtonian = 2 * np.sin(self.angles)**3
        self.cell_Cl_newtonian =  np.cos(self.angles) * 2 * np.sin(self.angles)**2

    def Cp_entire_vehicle(self, Cp_input):
        """
        Calculate normalized pressure coefficients over the entire lower surface.
        Area-weighted average of coefficients of pressure (eg: (Cp), lift (Cl), and drag (Cd)).

        Parameters
        ----------
        Cp_input: Array
            Prefered Cp distribution

        Returns
        -------
            - Cp_vehicle: Singular Cp value across entire vehicle.
        """
        Cp_vehicle = np.sum(Cp_input*self.cell_areas)/np.sum(self.cell_areas)

        return Cp_vehicle

    def export_to_vtk(self, output_filename):
        """Writes the mesh and the results per cell as a VTK file."""
        import pyvista as pv  # slow to load, and only needed here

        os.makedirs(os.path.dirname(output_filename) or ".", exist_ok=True)

        # Convert STL to PyVista Mesh
        points = self.mesh.vectors.reshape(-1, 3)  # Extract unique points
        faces = np.hstack([np.full((len(self.mesh.vectors), 1), 3),
                           np.arange(len(points)).reshape(-1, 3)]).astype(np.int64)

        pv_mesh = pv.PolyData(points, faces)

        # Assign cell data (per triangle)
        pv_mesh.cell_data["angles"] = np.degrees(self.angles)
        pv_mesh.cell_data["Mach"] = self.cell_mach
        pv_mesh.cell_data["Cp Exact"] = self.cell_Cp_exact
        pv_mesh.cell_data["Cl Exact"] = self.cell_Cl_exact
        pv_mesh.cell_data["Cd Exact"] = self.cell_Cd_exact
        pv_mesh.cell_data["Cp Newtonian"] = self.cell_Cp_newtonian
        pv_mesh.cell_data["Cl Newtonian"] = self.cell_Cl_newtonian
        pv_mesh.cell_data["Cd Newtonian"] = self.cell_Cd_newtonian

        pv_mesh.cell_data["T/T0"] = self.cell_T_T0
        pv_mesh.cell_data["rho/rho0"] = self.cell_rho_rho0
        pv_mesh.cell_data["normals"] = self.normal_vectors

        # Save as VTK
        pv_mesh.save(output_filename)
