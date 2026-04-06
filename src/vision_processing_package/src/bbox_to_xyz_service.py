#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from robot_interfaces.srv import BboxToXYZ


class BboxToXYZServiceNode(Node):
    def __init__(self):
        """Register the `bbox_to_xyz_service` endpoint and initialize node logging."""
        super().__init__('bbox_to_xyz_node')

        self.create_service(BboxToXYZ, 'bbox_to_xyz_service', self._handle_request)
        self.get_logger().info('BboxToXYZ Service ready.')

    def _handle_request(self, request, response):
        """
        # =====================================================================
        # STUDENT TO-DO
        # =====================================================================
        # PURPOSE:
        #   This service converts a 2-D bounding box (detected in a camera image)
        #   into a 3-D position (in millimetres) in the robot arm's world frame.
        #   Only the forward distance (x_mm) is estimated; lateral (y_mm) and
        #   vertical (z_mm) offsets are set to 0.0 for this simplified model.
        #
        # SERVICE INTERFACE  (robot_interfaces/srv/BboxToXYZ):
        #   Request fields:
        #     float32 bbox_x        – bounding-box centre x  (pixels or normalised)
        #     float32 bbox_y        – bounding-box centre y  (pixels or normalised)
        #     float32 bbox_width    – bounding-box width     (same units as above)
        #     float32 bbox_height   – bounding-box height    (same units as above)
        #     int32   image_width   – full image width  in pixels (0 = already normalised)
        #     int32   image_height  – full image height in pixels (0 = already normalised)
        #   Response fields:
        #     bool    success       – True if a valid distance was computed
        #     float32 x_mm          – estimated forward distance in mm
        #     float32 y_mm          – lateral offset in mm  (set to 0.0)
        #     float32 z_mm          – vertical offset in mm (set to 0.0)
        #
        # STEPS TO IMPLEMENT:
        #   1. NORMALISE the bbox values.
        #        - If image_height > 0, divide bbox_y and bbox_height by image_height
        #          to produce y_norm and h_norm in the range [0, 1].
        #        - Otherwise assume the values are already normalised.
        #
        #   2. COMPUTE the bottom-mid y normalised coordinate.
        #        - The bottom edge of the bounding box sits closer to the camera
        #          and is a more stable depth cue than the centre.
        #        - bottom_mid_y_norm = y_norm + (h_norm / 2.0)
        #
        #   3. VALIDATE the result.
        #        - If bottom_mid_y_norm <= 0, the input is invalid.
        #        - Log an error, set response.success = False, zero all mm fields,
        #          and return the response early.
        #
        #   4. APPLY the power-law calibration to estimate forward distance.
        #        - The mapping was obtained empirically; use the formula:
        #              x_mm = a * (bottom_mid_y_norm ^ b)
        #          where a = 119.25232 and b = -1.31798.
        #        - A larger normalised y (object appears lower / closer to the
        #          camera's bottom edge) maps to a shorter forward distance.
        #
        #   5. POPULATE and RETURN the response.
        #        - Set response.success = True.
        #        - Set response.x_mm to the computed value (cast to float).
        #        - Set response.y_mm = 0.0 and response.z_mm = 0.0.
        #        - Log an info message showing bottom_mid_y_norm and x_mm.
        #        - Return the response object.
        # =====================================================================
        """
        pass


def main(args=None):
    """Run the BboxToXYZ node until interrupted, then shut ROS down cleanly."""
    rclpy.init(args=args)
    node = BboxToXYZServiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()