import numpy as np
import pybullet
import open3d as o3d
from util.translate import Rotation, Transform
from util.misc import apply_noise
import matplotlib.pyplot as plt
import math


class Camera(object):
    """Virtual RGB-D camera based on the PyBullet camera interface.

    Attributes:
        intrinsic: The camera intrinsic parameters.
    """

    def __init__(self, physics_client, intrinsic, camera_params, near, far):
        self.intrinsic = intrinsic
        self.params = camera_params
        self.near = near
        self.far = far
        self.proj_matrix = _build_projection_matrix(intrinsic, near, far)
        self.p = physics_client
        self.add_noise = None

    # def render(self, extrinsic):
    #     """Render synthetic RGB and depth images.

    #     Args:
    #         extrinsic: Extrinsic parameters, T_cam_ref.
    #     """
    #     # Construct OpenGL compatible view and projection matrices.
    #     gl_view_matrix = extrinsic.as_matrix()
    #     gl_view_matrix[2,:] *= -1
    #     gl_view_matrix = gl_view_matrix.flatten(order="F")
    #     gl_proj_matrix = self.proj_matrix.flatten(order="F")

    #     result = self.p.getCameraImage(
    #         width=self.intrinsic.width,
    #         height=self.intrinsic.height,
    #         viewMatrix=gl_proj_matrix,
    #         projectionMatrix=gl_proj_matrix,
    #         renderer=pybullet.ER_BULLET_HARDWARE_OPENGL,
    #     )

    #     rgb, z_buffer = result[2][:, :, :3], result[3]
    #     depth = (
    #         1.0 * self.far * self.near / (self.far - (self.far - self.near) * z_buffer)
    #     )
    #     return rgb, depth

    def render(self, extrinsic):
        """Render synthetic RGB and depth images.

        Args:
            extrinsic: Extrinsic parameters, T_cam_ref.
        """
        # Construct OpenGL compatible view and projection matrices.
        camera_up_vector = [0, 0, 1]  # Up vector for the camera
        camera_target = calculate_camera_target(
            extrinsic["position"],
            self.params["camera_distance"],
            extrinsic["x_rotation"],
            self.params["camera_pitch"],
            self.params["camera_roll"],
        )
        # Compute camera matrix
        camera_matrix = self.p.computeViewMatrix(
            extrinsic["position"], camera_target, camera_up_vector
        )

        # Compute projection matrix
        projection_matrix = self.p.computeProjectionMatrixFOV(
            fov=60,
            aspect=float(self.intrinsic.width) / self.intrinsic.height,
            nearVal=self.near,
            farVal=self.far,
        )

        result = self.p.getCameraImage(
            self.intrinsic.width,
            self.intrinsic.height,
            camera_matrix,
            projection_matrix,
            renderer=pybullet.ER_BULLET_HARDWARE_OPENGL,
        )

        rgb, z_buffer = result[2][:, :, :3], result[3]
        depth = (
            1.0 * self.far * self.near / (self.far - (self.far - self.near) * z_buffer)
        )
        return rgb, depth, camera_matrix

    def acquire_point_cloud(self, origin, p=None):
        """
        Render synthetic depth images from n viewpoints and return the point cloud without relying on TSDF.
        """
        # Initialize variables
        point_cloud = o3d.geometry.PointCloud()

        # Calculate extrinsic parameters for each viewpoint
        extrinsics = camera_on_point(origin)

        # Iterate over each viewpoint
        # East -> North -> West -> South
        for iter,extrinsic in enumerate(extrinsics):
            # Render depth image
            # rgb, depth_img = self.render(extrinsic[1])

            rgb, depth_img, camera_matrix = self.render(extrinsic[1])

            true_extrinsics = np.array(camera_matrix).reshape(4,4).transpose()
            true_extrinsics[2,:] *=-1

            # R_mat = np.linalg.inv(np.array(camera_matrix).reshape(4,4).transpose())[:3,:3]

            # z_direction = R_mat[:,2]
            # y_direction = R_mat[:,1]
            # x_direction = R_mat[:,0]

            # x_end_p = (np.array(origin) + np.array(x_direction*2)).tolist()
            # x_line_id = p.addUserDebugLine(origin,x_end_p,[1,0,0])# y 轴
            # y_end_p = (np.array(origin) + np.array(y_direction*2)).tolist()
            # y_line_id = p.addUserDebugLine(origin,y_end_p,[0,1,0])# z轴
            # z_end_p = (np.array(origin) + np.array(z_direction*2)).tolist()
            # z_line_id = p.addUserDebugLine(origin,z_end_p,[0,0,1])

            # Add noise to depth image
            # depth_img = apply_noise(depth_img, self.add_noise)
            # plt.imshow(rgb)
            # plt.imshow(depth_img)
            # plt.show()

            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.array(rgb)),
                o3d.geometry.Image(depth_img),
                depth_scale=1.0,
                depth_trunc=20.0,
                convert_rgb_to_intensity=False,
            )

            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                width=self.intrinsic.width,
                height=self.intrinsic.height,
                fx=self.intrinsic.fx,
                fy=self.intrinsic.fy,
                cx=self.intrinsic.cx,
                cy=self.intrinsic.cy,
            )

            extrinsic_matrix = extrinsic[0].as_matrix()
            # pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            #     rgbd, intrinsic=intrinsic, extrinsic=extrinsic_matrix
            # )
            pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
                rgbd, intrinsic=intrinsic, extrinsic=true_extrinsics
            )

            points = np.asarray(pcd.points)
            points[:,2] = 2*origin[2] - points[:,2]

            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))

            # down_pcd = pcd.voxel_down_sample(voxel_size=0.1)
            # Create little balls for each point in point cloud
            # s_ball_radius = 0.1

            # for point in np.asarray(down_pcd.points):

            #     ball_visual_id = self.p.createVisualShape(
            #         shapeType=self.p.GEOM_SPHERE,
            #         radius=s_ball_radius,
            #         rgbaColor=[0, iter*0.2, 1-iter*0.2, 1],
            #     )  # Red color
            #     ball_body_id = self.p.createMultiBody(
            #         baseVisualShapeIndex=ball_visual_id,
            #         basePosition=point,
            #         baseOrientation=[0, 0, 0, 1],
            #     )

            # Merge point clouds from different viewpoints
            point_cloud += pcd

        return point_cloud


def _build_projection_matrix(intrinsic, near, far):
    perspective = np.array(
        [
            [intrinsic.fx, 0.0, -intrinsic.cx, 0.0],
            [0.0, intrinsic.fy, -intrinsic.cy, 0.0],
            [0.0, 0.0, near + far, near * far],
            [0.0, 0.0, -1.0, 0.0],
        ]
    )
    ortho = _gl_ortho(0.0, intrinsic.width, intrinsic.height, 0.0, near, far)
    return np.matmul(ortho, perspective)


def _gl_ortho(left, right, bottom, top, near, far):
    ortho = np.diag(
        [2.0 / (right - left), 2.0 / (top - bottom), -2.0 / (far - near), 1.0]
    )
    ortho[0, 3] = -(right + left) / (right - left)
    ortho[1, 3] = -(top + bottom) / (top - bottom)
    ortho[2, 3] = -(far + near) / (far - near)
    return ortho


def camera_on_point(point):

    def camera_on_point(point, theta):
        translation = np.array([point[0], point[1], point[2]])
        rotation = Rotation.from_euler("z", theta)
        rotation_matrix = rotation.as_matrix()
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = rotation_matrix
        extrinsic[:3, 3] = translation
        return extrinsic

    # Create a list of extrinsic matrices for 4 90 degree rotations along the z-axis
    extrinsics = []
    for i in range(4):
        theta_deg = i * 90
        theta = math.radians(theta_deg)
        extrinsic = camera_on_point(point, theta)
        extrinsics.append(
            (Transform.from_matrix(extrinsic).inverse(), {"x_rotation": theta_deg, "position": point})
        )

    return extrinsics


def calculate_camera_target(
    camera_position,
    camera_distance,
    camera_yaw,
    camera_pitch,
    camera_roll,
):
    # Convert angles to radians
    yaw_rad = math.radians(camera_yaw)
    pitch_rad = math.radians(camera_pitch)
    roll_rad = math.radians(camera_roll)

    # Calculate the position of the camera target
    camera_target_x = camera_position[0] + camera_distance * math.cos(
        yaw_rad
    ) * math.cos(pitch_rad)
    camera_target_y = camera_position[1] + camera_distance * math.sin(
        yaw_rad
    ) * math.cos(pitch_rad)
    camera_target_z = camera_position[2] + camera_distance * math.sin(pitch_rad)

    return [camera_target_x, camera_target_y, camera_target_z]
