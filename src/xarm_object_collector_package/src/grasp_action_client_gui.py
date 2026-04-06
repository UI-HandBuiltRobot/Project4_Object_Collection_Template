#!/usr/bin/env python3

"""
grasp_action_client_gui.py  –  xArm Grasp Action Client (GUI)
==============================================================

NOTE TO STUDENTS – PROVIDED TEST TOOL
--------------------------------------
This node is provided to you as a ready-made action *caller* so that you can
test your robot pipeline without needing to implement the full autonomous
decision loop first.  It sends a single `XArm` action goal to the
`xarm_grasp_action` action server (Object_collector_action_server.py) and
displays live camera feedback and stage-by-stage progress in a small Tkinter
window.

Later in the project, the same action goal will be triggered automatically by
the robot's internal logic, but until then you can use this GUI to drive the arm manually and verify that
each stage of the pipeline is working correctly.

How to use
----------
1. Launch your full system (camera, vision services, action server, etc.).
2. Run this node in a sourced terminal:

       ros2 run xarm_object_collector_package grasp_action_client_gui

3. Enter the detection index of the object you want to collect (default: 0),
   then click **Send Goal**.  Progress is shown in the stage bar and the live
   camera feed is displayed in the preview pane.

Equivalent terminal action call (no GUI)
-----------------------------------------
If you prefer to issue the goal directly from the command line without
launching this GUI, you can use the `ros2 action send_goal` command:

    ros2 action send_goal /xarm_grasp_action robot_interfaces/action/XArm \
        "{id: 0}"

If only a single item is visible, use id: 0. If more than one is visible, replace "id: 0" ith the 
zero-based index of the desired item.  Feedback messages will be printed to the terminal as the 
action server progresses through each stage.

Implementation notes
--------------------
- ROS 2 spinning runs in a background thread so the Tkinter event loop is
  never blocked.
- All GUI mutations are scheduled via `tkinter.after()` to remain thread-safe.
"""

import threading
import tkinter as tk
from tkinter import ttk
import base64

import cv2
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

from robot_interfaces.action import XArm  # Import the XArm action definition from robot_interfaces


# ── constants ────────────────────────────────────────────────────────────────
WINDOW_TITLE  = "xArm Object Collector"
ACTION_NAME   = "xarm_grasp_action"
CAMERA_TOPIC  = "camera1/image_raw"
PAD           = 10
PREVIEW_W     = 320
PREVIEW_H     = 240

STAGE_LABELS = {
    "stage_0_mid_carry":          "0/8  Moving to mid-carry start pose…",
    "stage_1_get_obj_properties": "1/8  Estimating object properties…",
    "stage_2_wrist_policy":       "2/8  Running wrist policy…",
    "stage_3_ga_planning":        "3/8  Planning trajectory (GA)…",
    "stage_4_wrist_and_open_gripper": "4/8  Positioning wrist + opening gripper…",
    "stage_5_play_trajectory":    "5/8  Moving to grasp position…",
    "stage_6_close_gripper":      "6/8  Closing gripper…",
    "stage_7_mid_carry":          "7/8  Lifting to carry position…",
    "stage_8_check_grasp":        "8/8  Checking grasp outcome…",
    "done":                        "Done",
}


# ── ROS 2 action-client node ─────────────────────────────────────────────────
class GraspClientNode(Node):

    def __init__(self):
        """Initialize action client, camera subscriber, and shared callback state."""
        super().__init__("grasp_action_client_gui_node")
        self._client = ActionClient(self, XArm, ACTION_NAME)
        self._goal_handle = None
        self._goal_lock   = threading.Lock()
        self._bridge = CvBridge()
        self._image_callback = None

        self.create_subscription(Image, CAMERA_TOPIC, self._on_image, 10)

    # ---- public API called from GUI thread ----------------------------------

    def send_goal(self, obj_id: int,
                  on_feedback, on_result):
        """
        Build and send a goal.  Callbacks are plain callables that will be
        invoked from the ROS executor thread; callers must marshal to the GUI
        thread themselves via tkinter.after().
        """
        if not self._client.wait_for_server(timeout_sec=2.0):
            on_result(success=False, message="Action server not available")
            return

        goal_msg = XArm.Goal()
        goal_msg.id = int(obj_id)

        send_future = self._client.send_goal_async(
            goal_msg,
            feedback_callback=lambda fb_handle: on_feedback(
                fb_handle.feedback.current_stage,
                fb_handle.feedback.progress,
            ),
        )
        send_future.add_done_callback(
            lambda f: self._on_goal_accepted(f, on_result)
        )

    def cancel_goal(self):
        """Request cancellation of the active action goal, if one exists."""
        with self._goal_lock:
            gh = self._goal_handle
        if gh is not None:
            gh.cancel_goal_async()

    def set_image_callback(self, callback):
        """Register GUI-provided frame callback invoked by `_on_image()`."""
        self._image_callback = callback

    # ---- private ------------------------------------------------------------

    def _on_goal_accepted(self, future, on_result):
        """Store accepted goal handle and attach `_on_result()` to completion future."""
        goal_handle = future.result()
        if not goal_handle.accepted:
            on_result(success=False, message="Goal rejected by server")
            return

        with self._goal_lock:
            self._goal_handle = goal_handle

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(
            lambda f: self._on_result(f, on_result)
        )

    def _on_result(self, future, on_result):
        """Translate action completion status into a user-facing success message."""
        with self._goal_lock:
            self._goal_handle = None
        try:
            wrapped = future.result()
            # wrapped.status: 4 = SUCCEEDED, 6 = ABORTED, 5 = CANCELED
            from action_msgs.msg import GoalStatus  # type: ignore
            succeeded = wrapped.status == GoalStatus.STATUS_SUCCEEDED
            value     = wrapped.result.current_number
            msg       = "Object collected ✓" if succeeded else "Missed or aborted"
            on_result(success=succeeded, message=msg)
        except Exception as exc:
            on_result(success=False, message=f"Result error: {exc}")

    def _on_image(self, msg: Image):
        """Convert ROS image to OpenCV BGR and forward to the GUI callback."""
        if self._image_callback is None:
            return
        try:
            frame_bgr = self._bridge.imgmsg_to_cv2(msg, 'bgr8')
            self._image_callback(frame_bgr)
        except Exception as exc:
            self.get_logger().debug(f"Image conversion failed: {exc}")


# ── Tkinter GUI ───────────────────────────────────────────────────────────────
class GraspGUI:

    def __init__(self, root: tk.Tk, node: GraspClientNode):
        """Build Tk UI and bind GUI handlers to the ROS-backed node API."""
        self._root = root
        self._node = node
        self._busy = False
        self._preview_image = None
        self._preview_var = tk.StringVar(value="Waiting for camera feed...")

        root.title(WINDOW_TITLE)
        root.resizable(False, False)
        self._build_ui()
        self._node.set_image_callback(self._on_image_ros)

    # ---- layout -------------------------------------------------------------

    def _build_ui(self):
        """Construct controls, preview, progress widgets, and result/status labels."""
        root = self._root
        root.configure(padx=PAD * 2, pady=PAD * 2)

        # ── parameter row ────────────────────────────────────────────────────
        params_frame = ttk.LabelFrame(root, text="Goal parameters", padding=PAD)
        params_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, PAD))

        ttk.Label(params_frame, text="Object ID:").grid(row=0, column=0, sticky="w")
        self._id_var = tk.IntVar(value=0)
        ttk.Spinbox(params_frame, from_=0, to=99, textvariable=self._id_var, width=6)\
            .grid(row=0, column=1, sticky="w", padx=(PAD, PAD * 3))

        # ── action buttons ───────────────────────────────────────────────────
        btn_frame = ttk.Frame(root)
        btn_frame.grid(row=1, column=0, columnspan=2, pady=(0, PAD))

        self._start_btn = ttk.Button(
            btn_frame, text="Initiate Pickup",
            command=self._on_start, width=18,
        )
        self._start_btn.pack(side="left", padx=(0, PAD))

        self._cancel_btn = ttk.Button(
            btn_frame, text="Cancel",
            command=self._on_cancel, width=10, state="disabled",
        )
        self._cancel_btn.pack(side="left")

        # ── image preview ────────────────────────────────────────────────────
        preview_frame = ttk.LabelFrame(root, text=f"Camera Preview ({CAMERA_TOPIC})", padding=PAD)
        preview_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, PAD))

        self._preview_lbl = ttk.Label(preview_frame, textvariable=self._preview_var, anchor="center")
        self._preview_lbl.configure(width=PREVIEW_W // 7)
        self._preview_lbl.grid(row=0, column=0)

        # ── progress bar ─────────────────────────────────────────────────────
        self._progress_var = tk.DoubleVar(value=0.0)
        self._progress_bar = ttk.Progressbar(
            root, variable=self._progress_var, maximum=1.0, length=360,
        )
        self._progress_bar.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, PAD // 2))

        # ── stage label ──────────────────────────────────────────────────────
        self._stage_var = tk.StringVar(value="Idle")
        ttk.Label(root, textvariable=self._stage_var, anchor="w", width=46,
                  foreground="#444")\
            .grid(row=4, column=0, columnspan=2, sticky="w")

        # ── result label ─────────────────────────────────────────────────────
        self._result_var = tk.StringVar(value="")
        self._result_lbl = ttk.Label(root, textvariable=self._result_var,
                                     font=("TkDefaultFont", 11, "bold"))
        self._result_lbl.grid(row=5, column=0, columnspan=2, pady=(PAD, 0))

    # ---- button handlers (GUI thread) ----------------------------------------

    def _on_start(self):
        """Read GUI inputs, reset status, and dispatch `send_goal()` on a background thread."""
        if self._busy:
            return
        try:
            obj_id = self._id_var.get()
        except tk.TclError:
            self._set_result("Invalid parameter values", success=False)
            return

        self._set_busy(True)
        self._stage_var.set("Connecting to action server…")
        self._result_var.set("")
        self._progress_var.set(0.0)

        # Send goal from executor thread to avoid blocking the GUI
        threading.Thread(
            target=self._node.send_goal,
            args=(obj_id,
                  self._on_feedback_ros,
                  self._on_result_ros),
            daemon=True,
        ).start()

    def _on_cancel(self):
        """Forward cancel request to the node and update stage text."""
        self._node.cancel_goal()
        self._stage_var.set("Canceling…")

    # ---- ROS callbacks → marshal to GUI thread via after() ------------------

    def _on_feedback_ros(self, stage: str, progress: float):
        """Marshal action feedback from ROS thread to GUI thread via `after()`."""
        label = STAGE_LABELS.get(stage, stage)
        self._root.after(0, lambda: self._apply_feedback(label, progress))

    def _on_result_ros(self, success: bool, message: str):
        """Marshal action result callback to GUI thread for safe widget updates."""
        self._root.after(0, lambda: self._apply_result(success, message))

    def _on_image_ros(self, frame_bgr):
        """Marshal camera frame callback to GUI thread before creating `PhotoImage`."""
        # Create PhotoImage in GUI thread only.
        self._root.after(0, lambda: self._apply_image(frame_bgr))

    # ---- GUI-thread state mutations -----------------------------------------

    def _apply_feedback(self, label: str, progress: float):
        """Update progress bar and stage label from feedback payload."""
        self._stage_var.set(label)
        self._progress_var.set(min(1.0, max(0.0, float(progress))))

    def _apply_result(self, success: bool, message: str):
        """Apply terminal action status and release busy-state UI locks."""
        self._progress_var.set(1.0 if success else self._progress_var.get())
        self._stage_var.set("Done" if success else "Aborted")
        self._set_result(message, success=success)
        self._set_busy(False)

    def _apply_image(self, frame_bgr):
        """Resize/encode the camera frame and refresh preview image widget."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(frame_rgb, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)

        ok, encoded_png = cv2.imencode('.png', resized)
        if not ok:
            self._preview_var.set('Preview encode failed')
            return

        encoded = base64.b64encode(encoded_png.tobytes()).decode("ascii")
        self._preview_image = tk.PhotoImage(data=encoded, format='PNG')
        self._preview_lbl.configure(image=self._preview_image, text="")
        self._preview_var.set("")

    def _set_result(self, text: str, success: bool):
        """Render result message text with success/failure color coding."""
        self._result_var.set(text)
        self._result_lbl.configure(foreground="green" if success else "red")

    def _set_busy(self, busy: bool):
        """Toggle start/cancel buttons based on whether an action is in flight."""
        self._busy = busy
        self._start_btn.configure(state="disabled" if busy else "normal")
        self._cancel_btn.configure(state="normal" if busy else "disabled")


# ── entry point ───────────────────────────────────────────────────────────────
def main(args=None):
    """Start ROS spinning in background and run the Tk main loop in foreground."""
    rclpy.init(args=args)
    node = GraspClientNode()

    # ROS spin runs in a daemon background thread
    ros_thread = threading.Thread(
        target=rclpy.spin, args=(node,), daemon=True
    )
    ros_thread.start()

    root = tk.Tk()
    GraspGUI(root, node)

    try:
        root.mainloop()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
