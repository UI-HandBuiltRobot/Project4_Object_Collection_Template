#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

import numpy as np
import time

from robot_interfaces.action import XArm          
from robot_interfaces.srv import (                
    GetObjProperties,
    QLearning,
)

from controller_class import XARMController
from genetic_algorithm import GeneAlgo

# ================= CONSTANTS =================
MidCarry  = np.array([0.0, -14.25, 76.75, 0.0, 0.0])

GRIPPER_OPEN_COUNT = 211.0
GRIPPER_CLOSE_COUNT = 687.0
GRIPPER_BLOCK_TOLERANCE_COUNT = 100.0
MID_CARRY_DURATION_MS = 1000 # Time allowed for arm to reach MidCarry position after set_joint_state
ARM_SETTLE_SEC = 1.0
ARM_SERVO_IDS = XARMController.ARM_SERVO_IDS
TRAJ_SERVO_IDS = ARM_SERVO_IDS[:4]  # [6,5,4,3] controlled by GA trajectory only
WRIST_JOINT_INDEX = 4  # maps to servo 2 in controller_class.move_joint()


# ================= NODE =================
class GraspActionNode(Node):

    def __init__(self):
        """Create hardware controller, service clients, and the `xarm_grasp_action` server."""
        super().__init__('grasping_commander_action_node')

        # Direct hardware controller — owns the USB connection
        self.xarm = XARMController()
        self.get_logger().info("XARMController initialized")

        cb_group = ReentrantCallbackGroup()

        # Service clients
        self.obj_props_client = self.create_client(
            GetObjProperties, 'get_obj_properties_service', callback_group=cb_group
        )
        self.q_learning_client = self.create_client(
            QLearning, 'analyze_table', callback_group=cb_group
        )

        # Action server
        self._action_server = ActionServer(
            self,
            XArm,
            'xarm_grasp_action',
            self.execute_callback,
            callback_group=cb_group,
        )

        self.get_logger().info("Grasp Action Server ready.")

    # ================= LOW-LEVEL HELPERS =================

    def _publish_feedback(self, goal_handle, stage, progress, success=False):
        """
        STUDENT TO-DO:
        Build and publish an `XArm.Feedback` message.

        Expected behavior:
          1. Create `fb = XArm.Feedback()`.
          2. Fill `fb.current_stage`, `fb.progress`, and `fb.success`.
          3. Call `goal_handle.publish_feedback(fb)`.
        """
        pass

    def _make_result(self, value):
        """
        STUDENT TO-DO:
        Build and return an `XArm.Result` message.

        Expected behavior:
          1. Create `result = XArm.Result()`.
          2. Set `result.current_number` from `value`.
          3. Return `result`.
        """
        result = XArm.Result()
        result.current_number = int(value)
        return result

    # ================= MAIN ACTION =================

    def execute_callback(self, goal_handle):
        """
        STUDENT TO-DO:
        Implement the 8-stage collect-object action pipeline.

        Keep the stage order and feedback labels shown below.
        For each stage, handle:
          - cancel requests (`goal_handle.is_cancel_requested`),
          - service/motion failures,
          - action terminal state (`succeed`, `abort`, `canceled`), and
          - integer result payload via `_make_result(...)`.
        """
        request = goal_handle.request
        obj_id = request.id
        self.get_logger().info(f"Collect-object action received: id={obj_id}")

        # ---- STAGE 0: Move to mid-carry ----
        self._publish_feedback(goal_handle, "stage_0_mid_carry", 0.02)
        success = self.xarm.set_joint_state(
            MidCarry,
            servo_ids=ARM_SERVO_IDS,
            duration_vector=[MID_CARRY_DURATION_MS] * len(ARM_SERVO_IDS),
            radians=False,
        )
        if not success:
            self.get_logger().error("Stage 0 failed: could not move to MidCarry")
            goal_handle.abort()
            return self._make_result(0)

        # Per design: cancellations are checked between stages (not during sleep).
        time.sleep(ARM_SETTLE_SEC)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
            return self._make_result(0)

        # ---- STAGE 1: Estimate object properties ----
        # Reference implementation: direct service call with wait/async/poll/validate.
        self._publish_feedback(goal_handle, "stage_1_get_obj_properties", 0.05)
        obj_req = GetObjProperties.Request()
        obj_req.id = int(obj_id)
        obj_future = self.obj_props_client.call_async(obj_req) # future is used for polling the result of the async call

        stage_1_timeout_sec = 15 # generous timeout to account for slow model inference; adjust as needed based on your system's performance
        stage_1_deadline = time.time() + stage_1_timeout_sec
        while rclpy.ok() and not obj_future.done():
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                return self._make_result(0)
            if time.time() > stage_1_deadline:
                self.get_logger().error(
                    f"Stage 1 failed: GetObjProperties timed out after {stage_1_timeout_sec:.1f}s"
                )
                goal_handle.abort()
                return self._make_result(0)
            time.sleep(0.05)

        try:
            obj_props = obj_future.result()
        except Exception as exc:
            self.get_logger().error(f"Stage 1 failed: GetObjProperties raised: {exc}")
            goal_handle.abort()
            return self._make_result(0)

        if obj_props is None or not obj_props.success:
            self.get_logger().error("Stage 1 failed: GetObjProperties returned unsuccessful response")
            goal_handle.abort()
            return self._make_result(0)

        # ---- STAGE 2: Q-learning wrist policy ----
        # TODO: Call QLearning service directly in this callback using an
        #       async call + polling loop + timeout/cancel checks; pass
        #       signed aspect ratio from
        #       stage 1 and extract selected wrist angle.

        # ---- STAGE 3: Plan trajectory with GeneAlgo ----
        # TODO: Build goal XYZ vector from mm coordinates and run GA planner.
        #       Validate non-empty waypoint output.

        # ---- STAGE 4: Open gripper ----
        # TODO: Move wrist joint to selected angle, open gripper, and wait
        #       with a direct sleep call.

        # ---- STAGE 5: Play trajectory to grasp position ----
        # TODO: Stream dense waypoints to arm joints with cancel support.

        # ---- STAGE 6: Close gripper ----
        # TODO: Close gripper and wait with a direct sleep call.

        # ---- STAGE 7: Move to mid-carry ----
        # TODO: Return arm to MidCarry pose and wait for settle with
        #       a direct sleep call.

        # ---- STAGE 8: Check grasp outcome ----
        # TODO: Read gripper count, infer grasp success using tolerance,
        #       publish final feedback, and finalize goal state.

        # Skeleton default behavior until stages are implemented.
        goal_handle.abort()
        return self._make_result(0)


# ================= MAIN =================

def main(args=None):
    """Launch the action node with a multithreaded executor and handle shutdown cleanup."""
    rclpy.init(args=args)
    node = GraspActionNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
