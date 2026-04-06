#!/usr/bin/env python3
"""
process_object_vision.py  –  VisionInferenceService Node
=========================================================
ROS2 node: vision_inference_service

Overview
--------
This node bridges the camera feed and the Roboflow cloud inference API,
exposing the detection and property-extraction results as ROS2 services
that higher-level planning nodes (e.g. the xArm object-collector action
server) can call on demand.

Services hosted by this node
-----------------------------
1. detect_objects_service_v2  (robot_interfaces/srv/DetectObjectsV2)
   ---------------------------------------------------------------
   Captures the latest cached camera frame, optionally rotates it by the
   angle supplied in the request, and submits the image to the Roboflow
   hosted inference API.  Returns an ImgDetectionData message containing
   bounding-box centres, dimensions, class labels, confidence scores, and
   aspect ratios for every detected object.

2. get_obj_properties_service  (robot_interfaces/srv/GetObjProperties)
   ------------------------------------------------------------------
   High-level pipeline that composes the two service calls above:
     a) Calls detect_objects_service_v2 (upright)   → base detection
     b) Calls detect_objects_service_v2 (rotated by SIGNED_AR_ROTATION_DEGREES)
                                                     → rotated detection
     c) Computes the *signed* aspect ratio by comparing W/H before and
        after rotation (sign indicates object orientation).
     d) Calls bbox_to_xyz_service to convert the bounding-box pixel
        position into a forward distance estimate (x_mm) in the robot
        arm's world frame.
   Returns all of the above along with the raw bbox coordinates and
   the Roboflow class label for the target object.

Services consumed by this node
--------------------------------
• detect_objects_service_v2  – called re-entrantly (client + server on
                                the same node) via a ReentrantCallbackGroup.
• bbox_to_xyz_service         – provided by bbox_to_xyz_service.py; converts
                                 a bounding-box bottom-mid y coordinate into
                                 forward distance using a power-law calibration.

Node roadmap / method index
----------------------------
__init__                     – Subscribe to camera; register service servers
                               and clients.
image_callback               – Cache the latest camera frame.
handle_detect_objects        – Server handler for detect_objects_service_v2.
handle_get_obj_properties    – Server handler for get_obj_properties_service.
call_detect_objects_service  – Internal synchronous client call helper.
call_bbox_to_xyz_service     – Internal synchronous client call helper.
extract_detection_by_index   – Unpack a single detection from parallel arrays.
match_rotated_detection      – Geometrically match a detection across frames.
apply_optional_rotation      – Affine-rotate a BGR image about its centre.
run_roboflow_inference       – Encode, POST, and parse Roboflow API response.
_aspect_ratio                – Compute W/H ratio from a detection dict.
main                         – Spin node under a MultiThreadedExecutor.
"""

import base64
import math
import time

import cv2
import requests
import rclpy
from cv_bridge import CvBridge
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image

from robot_interfaces.msg import ImgDetectionData
from robot_interfaces.srv import BboxToXYZ, DetectObjectsV2, GetObjProperties


class VisionInferenceService(Node):
    CAMERA_TOPIC = 'camera1/image_raw'                      # ROS topic published by the USB camera node
    DETECT_SERVICE_NAME = 'detect_objects_service_v2'          # Name of the object-detection service this node both hosts and calls internally
    OBJ_PROPERTIES_SERVICE_NAME = 'get_obj_properties_service' # Name of the combined property-extraction service exposed to action clients
    SIGNED_AR_ROTATION_DEGREES = '15'                          # Image rotation (degrees) applied during the second inference pass to determine AR sign
    ROBOFLOW_API_KEY = 'LOmSMYkTrpOfXucsFHfT'                 # API key for authenticating with the Roboflow cloud inference endpoint
    ROBOFLOW_API_URL = 'https://detect.roboflow.com'           # Base URL for the Roboflow hosted inference REST API
    ROBOFLOW_MODEL_ID = 'qlearning_block_ar'                   # Roboflow project / model identifier to query
    ROBOFLOW_MODEL_VERSION = '3'                               # Deployed model version number to query

    def __init__(self):
        """
        Initialise the VisionInferenceService ROS2 node.

        Sets up the following:
          - A CvBridge for converting ROS Image messages into OpenCV arrays.
          - A subscriber to the raw camera topic that continuously caches the
            latest frame for use by the service handlers.
          - Two service *servers* hosted by this node:
              * DetectObjectsV2     – runs Roboflow inference on the cached frame,
                                      with optional image rotation.
              * GetObjProperties    – orchestrates detection + signed aspect-ratio
                                      computation + XYZ distance estimation.
          - Two service *clients* used internally:
              * DetectObjectsV2     – called twice inside GetObjProperties (upright
                                      and rotated passes).
              * BboxToXYZ           – converts a detected bounding-box position into
                                      a robot-arm world-frame coordinate (mm).

        All services share a ReentrantCallbackGroup so that GetObjProperties can
        call DetectObjectsV2 re-entrantly within the MultiThreadedExecutor without
        causing a deadlock.
        """
        super().__init__('vision_inference_service')

        self.bridge = CvBridge()
        self.latest_frame = None
        cb_group = ReentrantCallbackGroup()

        self.create_subscription(Image, self.CAMERA_TOPIC, self.image_callback, 10)
        self.create_service(
            DetectObjectsV2,
            self.DETECT_SERVICE_NAME,
            self.handle_detect_objects,
            callback_group=cb_group,
        )
        self.create_service(
            GetObjProperties,
            self.OBJ_PROPERTIES_SERVICE_NAME,
            self.handle_get_obj_properties,
            callback_group=cb_group,
        )
        self.detect_client = self.create_client(
            DetectObjectsV2,
            self.DETECT_SERVICE_NAME,
            callback_group=cb_group,
        )
        self.bbox_xyz_client = self.create_client(
            BboxToXYZ,
            'bbox_to_xyz_service',
            callback_group=cb_group,
        )

        self.get_logger().info('VisionInferenceService initialized.')

    def image_callback(self, msg: Image):
        """
        ROS subscriber callback that caches the most recent camera frame.

        Converts the incoming `sensor_msgs/Image` message to an OpenCV BGR
        NumPy array via CvBridge and stores it in `self.latest_frame`.  Service
        handlers read this attribute whenever they need the current camera view,
        so it must be kept up to date by this callback.

        Args:
            msg (sensor_msgs.msg.Image): The latest raw image message arriving
                                         on `CAMERA_TOPIC`.
        """
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as exc:
            self.get_logger().error(f'Image decode failed: {exc}')

    def handle_detect_objects(self, request, response):
        """
        Service handler for the `DetectObjectsV2` endpoint.

        Optionally rotates the latest cached camera frame by the angle specified
        in `request.rotation_degrees`, then submits it to the Roboflow inference
        API.  The resulting detections are packed into an `ImgDetectionData`
        message and attached to the response.

        Args:
            request  (DetectObjectsV2.Request):
                id (int)               – Caller-chosen detection index (stored in the
                                         request but not used for filtering at this stage).
                rotation_degrees (str) – Degrees to rotate the image before inference;
                                         pass an empty string for no rotation.
            response (DetectObjectsV2.Response):
                detections (ImgDetectionData) – Populated with inference results on success.
                success    (bool)             – Set to False if no frame is available or
                                               if inference raises an exception.

        Returns:
            DetectObjectsV2.Response: The filled response object.
        """
        if self.latest_frame is None:
            response.success = False
            return response

        try:
            rotation_text = (request.rotation_degrees or '').strip()
            frame = self.apply_optional_rotation(self.latest_frame, rotation_text)
            response.detections = self.run_roboflow_inference(frame)
            response.success = True
        except Exception as exc:
            self.get_logger().error(f'DetectObjectsV2 failed: {exc}')
            response.success = False

        return response

    def handle_get_obj_properties(self, request, response):
        """
        Service handler for the `GetObjProperties` endpoint.

        Orchestrates the full object-property pipeline:
          1. Calls DetectObjectsV2 *without* rotation to obtain the base detection
             (class name, bounding-box centre, size).
          2. Calls DetectObjectsV2 *with* `SIGNED_AR_ROTATION_DEGREES` rotation to
             obtain a second inference pass on the same object.
          3. Extracts the target detection from each result by index / class match.
          4. Computes the raw aspect ratio (W/H) from the base detection and from
             the rotated detection.
          5. Assigns the *sign* of the AR: positive when rotating the image
             *increased* the AR (object appears wider after rotation, implying it is
             oriented one way), negative otherwise.
          6. Calls BboxToXYZ to convert the base bounding-box centre into robot
             arm-frame coordinates (x_mm, y_mm, z_mm).
          7. Packs all results into the response.

        Args:
            request  (GetObjProperties.Request):
                id (int) – Zero-based index of the target detection within the list
                            returned by DetectObjectsV2.
            response (GetObjProperties.Response):
                success             (bool)  – True on full success.
                signed_aspect_ratio (float) – Signed W/H of the detected object.
                class_name          (str)   – Roboflow class label.
                x, y, width, height (float) – Bounding-box in image pixels.
                x_mm, y_mm, z_mm    (float) – Position in arm world-frame (mm).

        Returns:
            GetObjProperties.Response: Fully populated response, or zeroed-out
            with success=False on any failure.
        """

        try:
            base_resp = self.call_detect_objects_service(request.id, '')
            rot_text = self.SIGNED_AR_ROTATION_DEGREES
            rotated_resp = self.call_detect_objects_service(request.id, rot_text)

            base_det = self.extract_detection_by_index(base_resp.detections, request.id)
            rotated_det = self.match_rotated_detection(
                rotated_resp.detections,
                base_det,
                rot_text,
                base_resp.detections.image_width,
                base_resp.detections.image_height,
            )

            raw_ar = self._aspect_ratio(base_det)
            rotated_ar = self._aspect_ratio(rotated_det)
            signed_ar = abs(raw_ar) if (rotated_ar - raw_ar) >= 0.0 else -abs(raw_ar)
            xyz_resp = self.call_bbox_to_xyz_service(
                base_det['x'],
                base_det['y'],
                base_det['width'],
                base_det['height'],
                base_resp.detections.image_width,
                base_resp.detections.image_height,
            )

            response.success = True
            response.signed_aspect_ratio = float(signed_ar)
            response.class_name = str(base_det['class_name'])
            response.x = float(base_det['x'])
            response.y = float(base_det['y'])
            response.width = float(base_det['width'])
            response.height = float(base_det['height'])
            response.x_mm = float(xyz_resp.x_mm)
            response.y_mm = float(xyz_resp.y_mm)
            response.z_mm = float(xyz_resp.z_mm)
        except Exception as exc:
            self.get_logger().error(f'GetObjProperties failed: {exc}')
            response.success = False
            response.signed_aspect_ratio = 0.0
            response.class_name = ''
            response.x = 0.0
            response.y = 0.0
            response.width = 0.0
            response.height = 0.0
            response.x_mm = 0.0
            response.y_mm = 0.0
            response.z_mm = 0.0

        return response

    def call_detect_objects_service(self, request_id, rotation_degrees_text):
        """
        Synchronously call the DetectObjectsV2 service and return its result.

        Waits up to 2 s for the service to become available before sending the
        request.  Once sent, busy-polls the returned future for up to 5 s before
        declaring a timeout.  Raises a RuntimeError on any failure so callers can
        handle errors in a uniform way.

        Args:
            request_id            (int): Detection index to embed in the request.
            rotation_degrees_text (str): Rotation angle string forwarded to the
                                         service handler; empty string = no rotation.

        Returns:
            DetectObjectsV2.Response: The successful response from the detection
            service, containing an `ImgDetectionData` detections message.

        Raises:
            RuntimeError: If the service is unavailable, the call times out, or
                          the service returns success=False.
        """
        if not self.detect_client.wait_for_service(timeout_sec=2.0):
            raise RuntimeError('DetectObjectsV2 service unavailable.')

        req = DetectObjectsV2.Request()
        req.id = int(request_id)
        req.rotation_degrees = str(rotation_degrees_text)

        future = self.detect_client.call_async(req)
        start_time = time.perf_counter()
        while not future.done():
            if (time.perf_counter() - start_time) > 5.0:
                raise RuntimeError('DetectObjectsV2 timed out.')
            time.sleep(0.01)

        result = future.result()
        if result is None or not result.success:
            raise RuntimeError('DetectObjectsV2 call failed.')

        return result

    def call_bbox_to_xyz_service(
        self,
        bbox_x,
        bbox_y,
        bbox_width,
        bbox_height,
        image_width,
        image_height,
    ):
        """
        Synchronously call the BboxToXYZ service and return its result.

        Waits up to 2 s for the service to become available, builds the request
        from the provided bounding-box data, then busy-polls the future for up
        to 5 s.  The BboxToXYZ service internally normalises the bbox bottom-mid
        y coordinate and applies a pre-calibrated power-law to estimate the
        object's forward distance from the camera (x_mm).

        Args:
            bbox_x       (float): Bounding-box centre x in pixels.
            bbox_y       (float): Bounding-box centre y in pixels.
            bbox_width   (float): Bounding-box width  in pixels.
            bbox_height  (float): Bounding-box height in pixels.
            image_width  (int)  : Full image width  in pixels (for normalisation).
            image_height (int)  : Full image height in pixels (for normalisation).

        Returns:
            BboxToXYZ.Response: Contains x_mm (forward distance), y_mm, z_mm,
            and a success flag.

        Raises:
            RuntimeError: If the service is unavailable, the call times out, or
                          the service returns success=False.
        """
        if not self.bbox_xyz_client.wait_for_service(timeout_sec=2.0):
            raise RuntimeError('BboxToXYZ service unavailable.')

        req = BboxToXYZ.Request()
        req.bbox_x = float(bbox_x)
        req.bbox_y = float(bbox_y)
        req.bbox_width = float(bbox_width)
        req.bbox_height = float(bbox_height)
        req.image_width = int(image_width)
        req.image_height = int(image_height)

        future = self.bbox_xyz_client.call_async(req)
        start_time = time.perf_counter()
        while not future.done():
            if (time.perf_counter() - start_time) > 5.0:
                raise RuntimeError('BboxToXYZ timed out.')
            time.sleep(0.01)

        result = future.result()
        if result is None or not result.success:
            raise RuntimeError('BboxToXYZ call failed.')

        return result

    def extract_detection_by_index(self, detections_msg, detection_index):
        """
        Extract a single detection from a parallel-array `ImgDetectionData` message.

        `ImgDetectionData` stores detections as several aligned lists (x, y, width,
        height, class_name, confidence).  This helper validates that:
          - At least one detection is present (all lists share the same length).
          - `detection_index` falls within the valid range.
        It then assembles and returns the requested detection as a plain dict.

        Args:
            detections_msg  (ImgDetectionData): The populated detection message
                                                 from a DetectObjectsV2 call.
            detection_index (int)             : Zero-based index of the desired
                                                detection.

        Returns:
            dict: With keys 'index', 'class_name', 'x', 'y', 'width', 'height'.

        Raises:
            RuntimeError: If no detections are present or the index is out of range.
        """
        count = min(
            len(detections_msg.x),
            len(detections_msg.y),
            len(detections_msg.width),
            len(detections_msg.height),
            len(detections_msg.class_name),
            len(detections_msg.confidence),
        )
        if count == 0:
            raise RuntimeError('No detections returned.')
        if detection_index < 0 or detection_index >= count:
            raise RuntimeError(f'Detection index {detection_index} out of range for {count}.')

        idx = int(detection_index)
        return {
            'index': idx,
            'class_name': detections_msg.class_name[idx],
            'x': float(detections_msg.x[idx]),
            'y': float(detections_msg.y[idx]),
            'width': float(detections_msg.width[idx]),
            'height': float(detections_msg.height[idx]),
        }

    def match_rotated_detection(
        self,
        detections_msg,
        base_detection,
        rotation_degrees_text,
        image_width,
        image_height,
    ):
        """
        Find the detection in a rotated-frame result that best corresponds to the
        base detection from the upright frame.

        The matching strategy is geometric:
          1. The expected position of the base bbox centre in the rotated image is
             computed by applying a 2-D rotation matrix (about the image centre)
             with the given rotation angle.
          2. Candidate detections are first filtered to those sharing the same class
             label as the base detection; if none match, all detections are considered.
          3. The candidate with the smallest Euclidean distance from the predicted
             rotated centre is selected.

        This is used to measure how the aspect ratio changes under rotation, which
        determines the sign of the signed AR feature.

        Args:
            detections_msg        (ImgDetectionData): Detections from the rotated
                                                       inference pass.
            base_detection        (dict)            : Detection dict from the upright
                                                       pass (keys: 'class_name', 'x',
                                                       'y', 'width', 'height').
            rotation_degrees_text (str)             : The rotation applied to produce
                                                       the rotated detections (e.g. '15').
            image_width           (int)             : Image width  in pixels (used to
                                                       compute the rotation centre).
            image_height          (int)             : Image height in pixels (used to
                                                       compute the rotation centre).

        Returns:
            dict: The best-matching detection dict from the rotated-frame results.

        Raises:
            RuntimeError: If no rotated detections are returned or if
                          `rotation_degrees_text` cannot be parsed as a float.
        """
        count = min(
            len(detections_msg.x),
            len(detections_msg.y),
            len(detections_msg.width),
            len(detections_msg.height),
            len(detections_msg.class_name),
            len(detections_msg.confidence),
        )
        if count == 0:
            raise RuntimeError('No detections were returned for rotated inference.')

        try:
            rotation_degrees = float(rotation_degrees_text)
        except ValueError as exc:
            raise RuntimeError(
                f'Invalid signed_ar_rotation_degrees value: {rotation_degrees_text}'
            ) from exc

        center_x = float(image_width) / 2.0
        center_y = float(image_height) / 2.0
        theta = math.radians(rotation_degrees)

        shifted_x = float(base_detection['x']) - center_x
        shifted_y = float(base_detection['y']) - center_y
        predicted_x = (shifted_x * math.cos(theta)) - (shifted_y * math.sin(theta)) + center_x
        predicted_y = (shifted_x * math.sin(theta)) + (shifted_y * math.cos(theta)) + center_y

        all_candidates = [
            {
                'index': int(i),
                'class_name': detections_msg.class_name[i],
                'x': float(detections_msg.x[i]),
                'y': float(detections_msg.y[i]),
                'width': float(detections_msg.width[i]),
                'height': float(detections_msg.height[i]),
            }
            for i in range(count)
        ]
        class_candidates = [
            detection
            for detection in all_candidates
            if detection['class_name'] == base_detection['class_name']
        ]
        candidates = class_candidates or all_candidates

        return min(
            candidates,
            key=lambda detection: math.hypot(
                detection['x'] - predicted_x,
                detection['y'] - predicted_y,
            ),
        )

    def apply_optional_rotation(self, image_bgr, rotation_text):
        """
        Optionally rotate a BGR image about its centre before inference.

        If `rotation_text` is an empty string the original image array is returned
        unchanged (no copy).  Otherwise, an affine rotation matrix is computed
        about the image centre and `cv2.warpAffine` is used to rotate the image by
        the specified number of degrees.  The output canvas size is kept equal to
        the input, so corners may be cropped for large rotations.

        Rotating the image before a second inference pass allows the aspect-ratio
        sign to be determined by comparing W/H before and after rotation.

        Args:
            image_bgr     (np.ndarray): Input BGR image as a NumPy array (H×W×3).
            rotation_text (str)       : Rotation angle in degrees as a string
                                        (positive = counter-clockwise in OpenCV),
                                        or '' for no rotation.

        Returns:
            np.ndarray: The original array (no rotation) or a new rotated BGR array.
        """
        if rotation_text == '':
            return image_bgr

        rotation_degrees = float(rotation_text)
        rotation_center = (image_bgr.shape[1] / 2.0, image_bgr.shape[0] / 2.0)
        rotation_matrix = cv2.getRotationMatrix2D(rotation_center, rotation_degrees, 1.0)
        return cv2.warpAffine(
            image_bgr,
            rotation_matrix,
            (image_bgr.shape[1], image_bgr.shape[0]),
        )

    def run_roboflow_inference(self, image_bgr):
        """
        Submit a BGR image to the Roboflow hosted inference API and parse the results.

        Steps:
          1. JPEG-encode the OpenCV image with `cv2.imencode`.
          2. Base64-encode the JPEG bytes for transmission as form data.
          3. HTTP POST to `<ROBOFLOW_API_URL>/<MODEL_ID>/<MODEL_VERSION>` with the
             API key as a query parameter.
          4. Parse the JSON response: extract the `predictions` list and the
             server-reported `time` field (falls back to measured round-trip time).
          5. Build and return an `ImgDetectionData` message with one entry per
             prediction, including class label, confidence, bbox centre/dimensions,
             and pre-computed aspect ratio (W/H).

        Args:
            image_bgr (np.ndarray): BGR image (H×W×3) to run inference on.

        Returns:
            ImgDetectionData: Populated detection message; the detection lists will
            be empty if Roboflow returns no predictions.

        Raises:
            RuntimeError: If JPEG encoding fails.
            requests.HTTPError: If the Roboflow API returns a non-2xx HTTP status.
        """

        success, encoded = cv2.imencode('.jpg', image_bgr)
        if not success:
            raise RuntimeError('Failed to encode image for Roboflow inference.')

        image_b64 = base64.b64encode(encoded.tobytes()).decode('utf-8')
        endpoint = (
            f'{self.ROBOFLOW_API_URL.rstrip("/")}/'
            f'{self.ROBOFLOW_MODEL_ID}/{self.ROBOFLOW_MODEL_VERSION}'
        )

        start_time = time.perf_counter()
        resp = requests.post(
            endpoint,
            params={'api_key': self.ROBOFLOW_API_KEY},
            data=image_b64,
            headers={'Content-Type': 'application/x-www-form-urlencoded'},
            timeout=10.0,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        resp.raise_for_status()
        data = resp.json()

        predictions = data.get('predictions', [])
        inference_time_ms = float(data.get('time', elapsed_ms / 1000.0)) * 1000.0

        msg = ImgDetectionData()
        msg.image_width = int(image_bgr.shape[1])
        msg.image_height = int(image_bgr.shape[0])
        msg.inference_time = inference_time_ms

        for pred in predictions:
            cx = float(pred.get('x', 0.0))
            cy = float(pred.get('y', 0.0))
            w = float(pred.get('width', 0.0))
            h = float(pred.get('height', 0.0))

            msg.detection_ids.append(str(pred.get('detection_id', '')))
            msg.x.append(cx)
            msg.y.append(cy)
            msg.width.append(w)
            msg.height.append(h)
            msg.distance.append(0.0)
            msg.class_name.append(str(pred.get('class', 'unknown')))
            msg.confidence.append(float(pred.get('confidence', 0.0)))
            msg.aspect_ratio.append((w / h) if h > 0.0 else 0.0)

        return msg

    def _aspect_ratio(self, detection):
        """
        Compute the width-to-height aspect ratio of a detection dict.

        The aspect ratio (W/H) is used as a shape feature for the object.  By
        comparing the AR before and after a small image rotation the calling code
        can infer the dominant orientation of the object and assign a sign.

        Args:
            detection (dict): A detection dict with float keys 'width' and 'height',
                              as returned by `extract_detection_by_index` or
                              `match_rotated_detection`.

        Returns:
            float: width / height ratio (always positive for valid bboxes).

        Raises:
            RuntimeError: If the detected bounding-box height is zero or negative,
                          which would produce a division-by-zero or meaningless result.
        """
        height = float(detection['height'])
        if height <= 0.0:
            raise RuntimeError('Detected bbox height must be positive.')
        return float(detection['width']) / height


def main(args=None):
    """
    Entry point for the `vision_inference_service` ROS2 node.

    Initialises RCL, instantiates the `VisionInferenceService` node, and attaches
    it to a `MultiThreadedExecutor` configured with 2 threads.  Using multiple
    threads is essential because `handle_get_obj_properties` makes synchronous
    calls back into `handle_detect_objects` on the same node – a single-threaded
    executor would deadlock waiting for its own callback to complete.  The
    executor spins until a KeyboardInterrupt (Ctrl-C) is received, after which
    the executor, node, and RCL are torn down cleanly.

    Args:
        args: Optional list of command-line arguments forwarded to `rclpy.init`.
              When None, `sys.argv` is used automatically.
    """
    rclpy.init(args=args)
    node = VisionInferenceService()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()