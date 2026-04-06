#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from robot_interfaces.srv import QLearning
import numpy as np
import os
import csv
from ament_index_python.packages import get_package_share_directory

class QLearningService(Node):

    def __init__(self):
        """Initialize the ROS2 service node and load the Q-policy table once.

        This sets configurable parameters, loads the policy CSV into memory,
        and creates the analyze_table service endpoint.
        """
        super().__init__('q_learning_service')

        self.declare_parameter('q_table_filename', 'q_table.csv')
        self.q_table_filename = self.get_parameter('q_table_filename').value

        self.aspect_bins = None
        self.wrist_angles = None
        self.q_values = None

        self._load_policy_table()

        # Create service
        self.srv = self.create_service(
            QLearning,
            'analyze_table',
            self.analyze_callback
        )

        self.get_logger().info("QLearning service ready")

    def _candidate_csv_paths(self):
        """Return possible on-disk locations for the configured Q-table file.

        Preferred order is package-share install path first, then local source
        path for development-time execution.
        """
        pkg_share = get_package_share_directory('xarm_object_collector_package')
        share_path = os.path.join(pkg_share, self.q_table_filename)
        local_src_path = os.path.join(os.path.dirname(__file__), self.q_table_filename)
        return [share_path, local_src_path]

    def _load_policy_table(self):
        """Load the policy table from CSV into numpy arrays.

        On any failure, the internal table fields are reset to None and a
        generic load-failed message is logged.
        """
        csv_path = None
        for candidate_path in self._candidate_csv_paths():
            if os.path.exists(candidate_path):
                csv_path = candidate_path
                break

        if csv_path is None:
            self.aspect_bins = None
            self.wrist_angles = None
            self.q_values = None
            self.get_logger().error('Q-table failed to load.')
            return

        self.get_logger().info(f"Loading Q-table from: {csv_path}")

        try:
            with open(csv_path, newline='') as csv_file:
                reader = csv.reader(csv_file)
                rows = list(reader)

            header = rows[0]
            self.wrist_angles = np.array([float(value) for value in header[1:]], dtype=float)

            aspect_bins = []
            q_values = []

            for row in rows[1:]:
                if not row:
                    continue

                aspect_bins.append(float(row[0]))
                q_values.append([float(value) for value in row[1:]])

            self.aspect_bins = np.array(aspect_bins, dtype=float)
            self.q_values = np.array(q_values, dtype=float)

            self.get_logger().info(
                f"Q-table loaded with shape {self.q_values.shape}; "
                f"bins={len(self.aspect_bins)} angles={len(self.wrist_angles)}"
            )
        except Exception:
            self.aspect_bins = None
            self.wrist_angles = None
            self.q_values = None
            self.get_logger().error('Q-table failed to load.')

    def analyze_callback(self, request, response):
        """
        # =====================================================================
        # STUDENT TO-DO
        # =====================================================================
        # PURPOSE:
        #   This is the main service callback for the Q-Learning wrist policy.
        #   Given an object's signed aspect ratio, it should look up the
        #   pre-trained Q-table to select the best wrist joint angle to adopt
        #   before attempting a grasp.
        #
        # SERVICE INTERFACE (robot_interfaces/srv/QLearning):
        #   Request fields:
        #     float32 aspect_ratio            – signed W/H aspect ratio from GetObjProperties
        #   Response fields:
        #     bool    success          – True if a valid wrist angle was found
        #     float32 wrist_angle      – target wrist joint angle in degrees
        #
        # STEPS TO IMPLEMENT:
        #   1. GUARD – Check that the Q-table was loaded successfully.
        #        - If self.aspect_bins, self.wrist_angles, or self.q_values is None,
        #          log an error, set response.success = False,
        #          set response.wrist_angle = 0.0, and return early.
        #
        #   2. EXTRACT the signed aspect ratio from the request.
        #        - Read request.aspect_ratio and cast to float.
        #
        #   3. FIND the nearest trained bin.
        #        - Compute the absolute difference between the input aspect ratio
        #          and every entry in self.aspect_bins.
        #        - Use np.argmin() to find the index of the closest bin.
        #
        #   4. SELECT the best action (wrist angle) for that bin.
        #        - Index self.q_values with the row index found in step 3.
        #        - Use np.argmax() on that row to find the action column with the
        #          highest Q-value.
        #        - Look up the corresponding angle in self.wrist_angles.
        #
        #   5. POPULATE and RETURN the response.
        #        - Set response.success = True.
        #        - Set response.wrist_angle to the selected angle (cast to float).
        #        - Log an info message including the input aspect ratio,
        #          the matched bin, the chosen angle, and
        #          the Q-value (useful for debugging).
        #        - Return the response object.
        #
        #   6. HANDLE exceptions.
        #        - Wrap steps 2-5 in a try/except block.
        #        - On any exception, log an error, set success=False,
        #          wrist_angle=0.0, and return the response.
        # =====================================================================
        """
        pass


def main(args=None):
    """Initialize ROS2, spin the QLearning service node, and shut down cleanly."""
    rclpy.init(args=args)
    node = QLearningService()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
