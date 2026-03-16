import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np

class CompressedImageViewer(Node):
    def __init__(self):
        super().__init__('compressed_image_viewer')
        
        self.declare_parameter('topic', 'quad_tile_image/compressed')
        topic = self.get_parameter('topic').get_parameter_value().string_value
        
        self.subscription = self.create_subscription(
            CompressedImage,
            topic,
            self.image_callback,
            10
        )
        self.get_logger().info(f'Subscribing to: {topic}')

    def image_callback(self, msg: CompressedImage):
        np_arr = np.frombuffer(msg.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if image is None:
            self.get_logger().warn('Failed to decode image')
            return
        
        cv2.imshow('Compressed Image', image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.get_logger().info('Quit requested, shutting down...')
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = CompressedImageViewer()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
