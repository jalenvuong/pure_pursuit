import math
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from visualization_msgs.msg import Marker


class PurePursuit(Node):
    def __init__(self):
        super().__init__('pure_pursuit')
        # put in parameters
        self.declare_parameter('waypoint_file', '/sim_ws/waypoints.csv')
        self.declare_parameter('lookahead', 1.0)
        self.declare_parameter('speed', 1.0)
        self.declare_parameter('wheelbase', 0.33)
        self.declare_parameter('max_steer', 0.4189)
        # assign the parameters to variables
        self.L = self.get_parameter('lookahead').value
        self.v = self.get_parameter('speed').value
        self.wb = self.get_parameter('wheelbase').value
        self.max_steer = self.get_parameter('max_steer').value
        # run the load points to get the points from the file
        self.wp = self.load_points(self.get_parameter('waypoint_file').value)
        # when odometry message run the odom_cb
        self.create_subscription(Odometry, '/ego_racecar/odom', self.odom_cb, 10)
        # makes it move
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        # RViz stuff
        self.path_pub = self.create_publisher(Marker, '/raceline_marker', 1)
        self.goal_pub = self.create_publisher(Marker, '/goal_marker', 1)
        # redraws line once per second, idk it helps it
        self.create_timer(1.0, self.publish_path)

    def load_points(self, fname, spacing=0.05):
        # read the file
        pts = np.loadtxt(fname, delimiter=',')
        # close loop by adding first point at end 
        pts = np.vstack([pts, pts[0]])
        # distance between each adjacent point (inputs are x and y differences)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        # running total distance
        s = np.concatenate([[0], np.cumsum(seg)])
        # even spacing distances along the entire length (for new splits)
        s_new = np.arange(0, s[-1], spacing)
        # figures out where to put the points by interpolating in between
        x = np.interp(s_new, s, pts[:, 0])
        y = np.interp(s_new, s, pts[:, 1])
        # print sanity check, outputs it into an array x by y
        self.get_logger().info(
            f'Loaded {len(pts)-1} clicks -> {len(s_new)} waypoints, loop length {s[-1]:.1f} m')
        return np.column_stack([x, y])

    def odom_cb(self, msg):
        # read pose
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = 2.0 * math.atan2(q.z, q.w)
        # gives every distance at once
        d = np.hypot(self.wp[:, 0] - x, self.wp[:, 1] - y)
        # index of closest point
        i0 = int(np.argmin(d))
        # create list of indices starting at the car's position and goes forward (wraps)
        n = len(self.wp)
        order = (i0 + np.arange(n)) % n
        # distances ordered to match the n
        far = np.where(d[order] >= self.L)[0]
        # starting at the first point which is the min dist, return the index stanting with min point
        j = order[far[0]] if len(far) else order[-1]
        # coordinate of each point in map coords
        gx, gy = self.wp[j]
        # compute steering, distance to goal point in map coords relative to car
        dx, dy = gx - x, gy - y
        yg = -math.sin(yaw) * dx + math.cos(yaw) * dy
        # pure pursuit formulae
        kappa = 2.0 * yg / (self.L ** 2)
        delta = math.atan(self.wb * kappa)
        delta = float(np.clip(delta, -self.max_steer, self.max_steer))
        # publish to drive so the car moves
        cmd = AckermannDriveStamped()
        cmd.drive.steering_angle = delta
        cmd.drive.speed = self.v
        self.drive_pub.publish(cmd)
        self.publish_goal(gx, gy)
    # marker point on RViz
    def publish_goal(self, gx, gy):
        m = Marker()
        m.header.frame_id = 'map'
        m.type = Marker.SPHERE
        m.id = 1
        m.pose.position.x, m.pose.position.y = float(gx), float(gy)
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.25
        m.color.r, m.color.g, m.color.a = 1.0, 0.8, 1.0
        self.goal_pub.publish(m)
    # path on RViz
    def publish_path(self):
        m = Marker()
        m.header.frame_id = 'map'
        m.type = Marker.LINE_STRIP
        m.id = 0
        m.pose.orientation.w = 1.0
        m.scale.x = 0.05
        m.color.g, m.color.a = 1.0, 1.0
        m.points = [Point(x=float(a), y=float(b)) for a, b in self.wp[::4]]
        self.path_pub.publish(m)


def main():
    rclpy.init()
    rclpy.spin(PurePursuit())


if __name__ == '__main__':
    main()