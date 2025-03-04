import os

send_debug_images = os.getenv('SEND_DEBUG_IMAGES', 'False').lower() in ('true', '1', 't')