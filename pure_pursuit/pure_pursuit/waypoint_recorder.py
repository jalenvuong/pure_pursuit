# import packages
import rclpy
from rclpy.node import Node
# 
from geometry_msgs.msg import PointStamped, Point
# 
from visualization_msgs.msg import Marker

class WaypointRecorder(Node):
    def __init__(self):
        #register it as waypoint_recorder
        super().__init__('waypoint_recorder')
        # where to save the file
        self.path = '/sim_ws/waypoints.csv'
        # opens file to write the points in, if already has existing points, it wipes
        self.f = open(self.path, 'w')
        # array for visual point markers
        self.pts = []
        # call cb when pointstamped (call func when hear message)
        self.create_subscription(PointStamped, '/clicked_point', self.cb, 10)
        # send out message 
        self.marker_pub = self.create_publisher(Marker, '/recorded_points', 10)
        # create timer to avoid points not showing up until the next click
        self.create_timer(1.0, self.publish_markers)
        # how many points
        self.n = 0
        # lil terminal msg for clarity
        self.get_logger().info(f'Click points in RViz (Publish Point). Saving to {self.path}')

    # define cb which gets called when you click point
    def cb(self, msg):
        # write onto that file the x and y value for each point
        self.f.write(f'{msg.point.x},{msg.point.y}\n')
        # force info to disc so ctrl c doesn't get rid of everything
        self.f.flush()
        # add point to the list
        self.pts.append(Point(x=msg.point.x, y=msg.point.y, z=0.05))
        # increment count and save coords (handy lil msg too)
        self.n += 1
        self.get_logger().info(f'Saved point {self.n}: ({msg.point.x:.2f}, {msg.point.y:.2f})')
        # publish the markers (see func)
        self.publish_markers()

    def make_marker(self, marker_id, marker_type, size, rgb):
        m = Marker()
        # coordinate frame of map
        m.header.frame_id = 'map'
        # no duplicates
        m.id = marker_id
        # which shape
        m.type = marker_type
        # in quats so 1.0 means no rotation
        m.pose.orientation.w = 1.0
        # sphere dimensions
        m.scale.x = m.scale.y = m.scale.z = size
        # color
        m.color.r, m.color.g, m.color.b = rgb
        # opacity (by default is 0 ?????)
        m.color.a = 1.0
        # copy of the points needed to draw
        m.points = list(self.pts)
        return m

    def publish_markers(self):
        # if empty, exit
        if not self.pts:
            return
        # make marker (points)
        dots = self.make_marker(0, Marker.SPHERE_LIST, 0.15, (1.0, 0.2, 0.2))
        # connecting line bw points
        line = self.make_marker(1, Marker.LINE_STRIP, 0.04, (0.2, 0.6, 1.0))
        # publish so they're visible
        self.marker_pub.publish(dots)
        self.marker_pub.publish(line)


def main():
    rclpy.init()
    # waits for msgs instead of just exiting
    rclpy.spin(WaypointRecorder())


if __name__ == '__main__':
    main()