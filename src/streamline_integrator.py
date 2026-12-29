import os

import numpy as np

import process_LE_points
from conical_flow_analyzer import ConicalFlowAnalyzer


class StreamlineIntegrator:
    def __init__(self, gamma, M1, theta_s, n_steps=50):
        """
        Initializes the streamline integrator.
        This includes creating an instance of the conical flow solver,
        as well as saving a data frame of useful solutions from the conical shock
        solutions from theta = [shock angle, cone angle].

        Parameters:
            gamma (float): Specific heat ratio for the fluid.
            M1 (float): Freestream Mach number upstream of the shock.
            theta_s (float): Shock wave angle in radians.
            n_steps (int): Integration steps per streamline.
        """
        self.n_steps = n_steps
        self.gamma = gamma
        self.M1 = M1
        self.theta_s = theta_s
        self.streamline_data = [] # store streamline points with ID

        # Create an instance of ConicalFlowAnalyzer
        self.conical_analyzer = ConicalFlowAnalyzer(M1, gamma)
        self.theta_c, _, _ = self.conical_analyzer.solve_taylor_maccoll(self.theta_s)

        # Tabulate post-shock flow properties from shock angle to the cone angle
        self.TM_tabulation = self.conical_analyzer.tabulate_tm_shock_to_cone(theta_s)

    def _dtheta_dlnx(self, theta):
        """Change of ray angle along a streamline per unit ln(x)."""
        table = self.TM_tabulation
        V_r = np.interp(theta, table['Theta (radians)'], table['V_r'])
        V_theta = np.interp(theta, table['Theta (radians)'], table['V_theta'])
        return V_theta * np.cos(theta) / (V_r * np.cos(theta) - V_theta * np.sin(theta))

    def trace_streamline(self, x, y, z, streamline_id):
        """
        Traces a streamline from a leading-edge (LE) point to the base plane.

        In conical flow the velocity depends only on the ray angle theta from
        the cone vertex, which is the coordinate origin, so with r = x/cos(theta)
        a streamline obeys

            d(theta)/d(ln x) = V_theta cos(theta) / (V_r cos(theta) - V_theta sin(theta))

        RK4 in ln(x) runs from the LE to x = 1 exactly, so the last point is on
        the base plane with nothing to correct afterwards.

        Parameters:
            x (float): Normalized x-coordinate of the LE point.
            y (float): Normalized y-coordinate of the LE point.
            z (float): Normalized z-coordinate of the LE point.
            streamline_id (int): Unique ID for this streamline.

        Returns:
            None (stores streamline points in self.streamline_data)
        """
        radius = np.hypot(y, z)
        theta = np.arctan2(radius, x)
        # The LE must lie on the shock cone; elsewhere this flow does not apply.
        # The tolerance admits fitted LE curves; the velocity just behind the
        # shock is used for a point slightly outside it.
        if not np.isclose(theta, self.theta_s, rtol=0, atol=np.radians(0.1)):
            raise ValueError(f"streamline {streamline_id} starts at a ray angle of {np.degrees(theta):.3f} deg, "
                             f"not on the {np.degrees(self.theta_s):.3f} deg shock cone")

        L = self.ref_length
        streamline_points = [[x * L, y * L, z * L, streamline_id, 0]]

        # A LE point already at the base (the wingtip) has no streamline to trace
        if x < 1:
            h = -np.log(x) / self.n_steps
            for order, x_i in enumerate(np.geomspace(x, 1, self.n_steps + 1)[1:], start=1):
                k1 = self._dtheta_dlnx(theta)
                k2 = self._dtheta_dlnx(theta + 0.5 * h * k1)
                k3 = self._dtheta_dlnx(theta + 0.5 * h * k2)
                k4 = self._dtheta_dlnx(theta + h * k3)
                theta += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

                # The flow has no swirl, so the streamline stays in its meridional plane
                w = x_i * np.tan(theta) / radius
                streamline_points.append([x_i * L, y * w * L, z * w * L, streamline_id, order])

        # Append streamline points to global data
        self.streamline_data.extend(streamline_points)

    def create_lower_surface(self):
        """
        Generates the lower surface by tracing streamlines from the leading-edge (LE) points.

        The function normalizes the LE points, traces each streamline, and prints the
        trajectory to the console.

        Parameters:
            None

        Returns:
            None
        """

        # Find the maximum x-coordinate to normalize the lengths
        self.ref_length = self.LE_points['X'].max()

        # Iterate over all LE points
        for index, row in self.LE_points.iterrows():

            # Grab points and normalize lengths
            x, y, z = row['X'], row['Y'], row['Z']
            x /= self.ref_length
            y /= self.ref_length
            z /= self.ref_length

            # Trace the streamline for the current LE point
            self.trace_streamline(x, y, z, streamline_id=index)

    def export_streamlines_dat(self, filename):
        """
        Exports the streamlines to a .dat file in a column format (x y z),
        with tab delimiters and the number of points at the top of each segment.

        Parameters:
            filename (str): Name of the output .dat file.

        Returns:
            None
        """
        output_dir = "src/outputs"
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "w") as f:
            for streamline_id in set(point[3] for point in self.streamline_data):
                # Filter out points that exceed ref_length
                streamline = [p for p in self.streamline_data if p[3] == streamline_id]

                if not streamline or len(streamline) == 1:
                    continue

                # Write the number of points in the streamline
                f.write(f"{len(streamline)}\n")

                # Write the coordinates with streamline_id and order
                for x, y, z, s_id, order in streamline:
                    f.write(f"{x}\t{y}\t{z}\n")

        print(f"Streamline segment data saved to {filename}")

    def close_streamline_segments(self, filename):
        """
        Closes the segments by adding additional segments connecting the first points
        and last points of adjacent streamlines.

        Parameters:
            filename (str): Name of the output .dat file.

        Returns:
            None
        """
        output_dir = "src/outputs"
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)

        # Get sorted unique streamline IDs
        streamline_ids = sorted(set(point[3] for point in self.streamline_data))

        # Extract first and last points of each streamline
        first_points = []
        last_points = []
        for streamline_id in streamline_ids:
            streamline = [p for p in self.streamline_data if p[3] == streamline_id]
            if streamline:
                first_points.append(streamline[0])  # First point of the streamline
                last_points.append(streamline[-1])  # Last point of the streamline

        # Append new segments to the file
        with open(filepath, "a") as f:

            # Connect first points of adjacent streamlines
            for i in range(len(first_points) - 1):
                f.write("2\n")
                f.write(f"{first_points[i][0]}\t{first_points[i][1]}\t{first_points[i][2]}\n")
                f.write(f"{first_points[i + 1][0]}\t{first_points[i + 1][1]}\t{first_points[i + 1][2]}\n")

            # Connect last points of adjacent streamlines
            for i in range(len(last_points) - 1):
                f.write("2\n")
                f.write(f"{last_points[i][0]}\t{last_points[i][1]}\t{last_points[i][2]}\n")
                f.write(f"{last_points[i + 1][0]}\t{last_points[i + 1][1]}\t{last_points[i + 1][2]}\n")

        print(f"Closing segments appended to {filename}")

# Example Usage
if __name__ == "__main__":
    # Initialize the streamline integrator with specific parameters
    integrator = StreamlineIntegrator(gamma=1.2, M1=10.0, theta_s=np.radians(20))

    # Extract leading-edge points from a file
    file_path = 'src/inputs/LeadingEdgeData_LeftSide.nmb'
    integrator.LE_points = process_LE_points.extract_points_from_file(file_path)

    # Create the lower surface by tracing streamlines
    integrator.create_lower_surface()

    # Export streamline data
    dat_filename = "streamlines.dat"
    integrator.export_streamlines_dat(dat_filename)

    # Close the streamline segments
    integrator.close_streamline_segments(dat_filename)
