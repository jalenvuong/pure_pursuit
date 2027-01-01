import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import (PoseArray, Pose, PoseStamped,
                               PoseWithCovarianceStamped)


def yaw_from_quat(q):
    # quat to yaw
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_angle(a):
    # wrap angle from -pi to pi
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class ParticleFilterNode(Node):
    def __init__(self):
        super().__init__('pf_node')
        # initialize parameters
        self.declare_parameter('num_particles', 100)
        self.declare_parameter('init_x', 0.0)
        self.declare_parameter('init_y', 0.0)
        self.declare_parameter('init_theta', 0.0)
        self.declare_parameter('init_std_xy', 0.3)
        self.declare_parameter('init_std_theta', 0.2)
        self.declare_parameter('noise_xy', 0.1)
        self.declare_parameter('noise_theta', 0.1)
        self.declare_parameter('num_beams', 24)
        self.declare_parameter('max_range', 6.0)
        self.declare_parameter('sigma', 0.5)
        self.declare_parameter('update_period', 0.1)
        # start with no value, used in later functions that start blank
        # (N, 3) array of xytheta
        self.particles = None
        # (N,) array of weights
        self.weights = None
        # 2D true false grid
        self.occupied = None
        self.last_odom_time = None
        self.last_update_time = None
        # for scoring only
        self.true_pose = None
        # map publish
        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE)
        # create a bunch of subscriptions
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, map_qos)
        self.odom_sub = self.create_subscription(
            Odometry, '/ego_racecar/odom', self.odom_callback, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        self.initpose_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/initialpose',
            self.initialpose_callback, 10)
        # publishers
        # cloud
        self.particle_pub = self.create_publisher(PoseArray, '/particles', 10)
        # estimate
        self.pose_pub = self.create_publisher(PoseStamped, '/pf_pose', 10)
        self.timer = self.create_timer(0.1, self.publish_particles)

    def map_callback(self, msg):
        self.resolution = msg.info.resolution
        self.origin_x = msg.info.origin.position.x
        self.origin_y = msg.info.origin.position.y
        self.width = msg.info.width
        self.height = msg.info.height
        # turn map data (1D list) into grid with occupied or unoccupied
        grid = np.array(msg.data, dtype=np.int8).reshape(self.height, self.width)
        # true = wall or unknown
        self.occupied = (grid != 0)
        self.get_logger().info(
            f'Map loaded: {self.width}x{self.height} cells, '
            f'{self.resolution} m/cell, origin=({self.origin_x}, {self.origin_y})')
        # if no particles initiate them
        if self.particles is None:
            self.init_particles(
                self.get_parameter('init_x').value,
                self.get_parameter('init_y').value,
                self.get_parameter('init_theta').value)

    def world_to_grid(self, x, y):
        # meters to cell indices
        # which column and row
        col = np.floor((x - self.origin_x) / self.resolution).astype(int)
        row = np.floor((y - self.origin_y) / self.resolution).astype(int)
        return row, col

    def init_particles(self, x, y, theta):
        # create value particles
        n = self.get_parameter('num_particles').value
        # position and heading spread
        std_xy = self.get_parameter('init_std_xy').value
        std_th = self.get_parameter('init_std_theta').value
        # (N, 3) array, for x y and theta with their random dists
        self.particles = np.zeros((n, 3))
        self.particles[:, 0] = x + np.random.normal(0.0, std_xy, n)
        self.particles[:, 1] = y + np.random.normal(0.0, std_xy, n)
        self.particles[:, 2] = theta + np.random.normal(0.0, std_th, n)
        # initially weights are just 1
        self.weights = np.ones(n) / n
        self.get_logger().info(f'Initialized {n} particles near ({x:.2f}, {y:.2f})')

    def initialpose_callback(self, msg):
        # get pose and put cloud at that plate (should pose estimate be used in RViz)
        p = msg.pose.pose
        self.init_particles(p.position.x, p.position.y,
                            yaw_from_quat(p.orientation))

    def publish_particles(self):
        # no particles yet
        if self.particles is None:
            return
        # create outgoing message PoseArray(), in map frame w/ timestamp
        msg = PoseArray()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        # 1 round per particle, add to list and publish
        for x, y, th in self.particles:
            pose = Pose()
            pose.position.x = float(x)
            pose.position.y = float(y)
            pose.orientation.z = math.sin(th / 2.0)
            pose.orientation.w = math.cos(th / 2.0)
            msg.poses.append(pose)
        self.particle_pub.publish(msg)

    def odom_callback(self, msg):
        # true pose (save for grading)
        p = msg.pose.pose
        self.true_pose = (p.position.x, p.position.y,
                          yaw_from_quat(p.orientation))
        # if no particles, update the time but do nothing
        now = self.get_clock().now()
        if self.last_odom_time is None or self.particles is None:
            self.last_odom_time = now
            return
        dt = (now - self.last_odom_time).nanoseconds * 1e-9
        self.last_odom_time = now
        # if no time passed, pass
        if dt <= 0.0:
            return
        v = msg.twist.twist.linear.x
        omega = msg.twist.twist.angular.z
        # move particles
        self.motion_update(v, omega, dt)

    def motion_update(self, v, omega, dt):
        n = len(self.particles)
        s = math.sqrt(dt)
        noise_xy = self.get_parameter('noise_xy').value
        noise_th = self.get_parameter('noise_theta').value
        # old headings
        th = self.particles[:, 2].copy()
        # add noise and stuff
        self.particles[:, 0] += v * np.cos(th) * dt + np.random.normal(0.0, noise_xy * s, n)
        self.particles[:, 1] += v * np.sin(th) * dt + np.random.normal(0.0, noise_xy * s, n)
        self.particles[:, 2] += omega * dt + np.random.normal(0.0, noise_th * s, n)
        self.particles[:, 2] = wrap_angle(self.particles[:, 2])
    
    def scan_callback(self, msg):
        # need particles and map
        if self.particles is None or self.occupied is None:
            return
        #if not the first update, then...
        now = self.get_clock().now()
        if self.last_update_time is not None:
            since = (now - self.last_update_time).nanoseconds * 1e-9
            # too soon
            if since < self.get_parameter('update_period').value:
                return
        # record update time
        self.last_update_time = now
        t0 = time.perf_counter()
        # get parameters
        num_beams = self.get_parameter('num_beams').value
        max_r = self.get_parameter('max_range').value
        # num_beams evenly spaced beams, initate all parts of them
        idx = np.linspace(0, len(msg.ranges) - 1, num_beams).astype(int)
        beam_angles = msg.angle_min + idx * msg.angle_increment
        z = np.array(msg.ranges, dtype=float)[idx]
        z[~np.isfinite(z)] = max_r
        z = np.clip(z, 0.0, max_r)
        # weigh particles by scan match then resample
        self.sensor_update(z, beam_angles, max_r)
        self.resample()
        # average into one pose
        x, y, th = self.estimate_pose()
        self.publish_estimate(x, y, th)

    def expected_ranges(self, poses, beam_angles, max_r):
        # step size in meters
        step = max(self.resolution, 0.05)
        # steps per ray
        n_steps = int(max_r / step)
        # distances step
        dists = np.arange(1, n_steps + 1) * step
        # direction of every beam , every particle (N, K) k is num of beams
        ang = poses[:, 2][:, None] + beam_angles[None, :]
        cos_a = np.cos(ang)[:, :, None]
        sin_a = np.sin(ang)[:, :, None]
        # x and y of every sample points
        px = poses[:, 0][:, None, None] + cos_a * dists[None, None, :]
        py = poses[:, 1][:, None, None] + sin_a * dists[None, None, :]
        # every point to grid cell, see if it intersects
        row, col = self.world_to_grid(px, py)
        inside = ((row >= 0) & (row < self.height) &
                  (col >= 0) & (col < self.width))
        row = np.clip(row, 0, self.height - 1)
        col = np.clip(col, 0, self.width - 1)
        blocked = self.occupied[row, col] | ~inside
        # step index of first hit, and if it hit anywhere, either give hit distance or max range
        first = np.argmax(blocked, axis=2)
        hit_any = np.any(blocked, axis=2)
        return np.where(hit_any, dists[first], max_r)

    def sensor_update(self, z, beam_angles, max_r):
        # weigh every particle
        zhat = self.expected_ranges(self.particles, beam_angles, max_r)
        # tolerance
        sigma = self.get_parameter('sigma').value
        # square error, log score (shift where best is zero)
        sq_err = (zhat - z[None, :]) ** 2
        log_w = -np.sum(sq_err, axis=1) / (2.0 * sigma ** 2)
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        # normalize so weight = sums to 1
        self.weights = w / np.sum(w)

    def resample(self):
        # num of particles 
        n = len(self.particles)
        positions = (np.arange(n) + np.random.uniform()) / n
        cumulative = np.cumsum(self.weights)
        cumulative[-1] = 1.0
        # which particle each pointer lands on 
        chosen = np.searchsorted(cumulative, positions)
        # make new cloud
        self.particles = self.particles[chosen]
        # reset weights
        self.weights = np.ones(n) / n

    def estimate_pose(self):
        # weighted average, for actual pose estimate
        w = self.weights
        x = np.sum(w * self.particles[:, 0])
        y = np.sum(w * self.particles[:, 1])
        s = np.sum(w * np.sin(self.particles[:, 2]))
        c = np.sum(w * np.cos(self.particles[:, 2]))
        return float(x), float(y), math.atan2(s, c)

    def publish_estimate(self, x, y, th):
        # send msg out for pose 
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.orientation.z = math.sin(th / 2.0)
        msg.pose.orientation.w = math.cos(th / 2.0)
        self.pose_pub.publish(msg)

    def log_error(self, now, x, y, th, ms):
        # 
        if self.true_pose is None:
            return
        tx, ty, tth = self.true_pose
        err_pos = math.hypot(x - tx, y - ty)
        err_th = abs(float(wrap_angle(th - tth)))
        t = now.nanoseconds * 1e-9
        self.log_file.write(
            f'{t:.3f},{x:.3f},{y:.3f},{th:.3f},{tx:.3f},{ty:.3f},{tth:.3f},'
            f'{err_pos:.3f},{err_th:.3f}\n')
        self.log_file.flush()
        self.get_logger().info(
            f'pos error = {err_pos:.2f} m   heading error = '
            f'{math.degrees(err_th):.1f} deg   (update {ms:.0f} ms)')


def main(args=None):
    rclpy.init(args=args)
    node = ParticleFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.log_file.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()