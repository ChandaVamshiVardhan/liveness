import os
import glob
from PIL import Image
from pillow_avif import AvifImagePlugin  # This imports AVIF support for Pillow

def convert_jpeg_to_avif(input_dir, output_dir, quality=50):
    """
    Convert JPEG images to AVIF format with specified quality.
    
    Args:
        input_dir (str): Directory containing JPEG images
        output_dir (str): Directory to save AVIF images
        quality (int): AVIF quality setting (0-100). Default is 50.
                       Higher values = better quality but larger file size.
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all JPEG files in input directory
    jpeg_files = glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.jpeg"))
    
    if not jpeg_files:
        print(f"No JPEG files found in {input_dir}")
        return
    
    print(f"Found {len(jpeg_files)} JPEG files to convert")
    
    for jpeg_file in jpeg_files:
        try:
            # Get base filename without extension
            base_name = os.path.basename(jpeg_file)
            file_name = os.path.splitext(base_name)[0]
            
            # Output file path
            avif_file = os.path.join(output_dir, f"{file_name}.avif")
            
            # Open and convert image
            with Image.open(jpeg_file) as img:
                # Convert to RGB if image has an alpha channel
                if img.mode in ('RGBA', 'LA'):
                    img = img.convert('RGB')
                
                # Save as AVIF with specified quality
                img.save(avif_file, quality=quality)
            
            original_size = os.path.getsize(jpeg_file)
            converted_size = os.path.getsize(avif_file)
            compression_ratio = (1 - (converted_size / original_size)) * 100
            
            print(f"Converted: {base_name} → {file_name}.avif")
            print(f"  Original: {original_size/1024:.2f} KB, AVIF: {converted_size/1024:.2f} KB")
            print(f"  Compression: {compression_ratio:.2f}% smaller")
            
        except Exception as e:
            print(f"Error converting {jpeg_file}: {e}")
    
    print("Conversion complete!")

def batch_convert_with_various_qualities(input_dir, output_dir, qualities=[30, 50, 70, 90]):
    """
    Convert JPEG images to AVIF with multiple quality settings for comparison.
    
    Args:
        input_dir (str): Directory containing JPEG images
        output_dir (str): Base directory to save AVIF images
        qualities (list): List of quality settings to use
    """
    for quality in qualities:
        quality_dir = os.path.join(output_dir, f"quality_{quality}")
        print(f"\nConverting with quality = {quality}")
        convert_jpeg_to_avif(input_dir, quality_dir, quality)

# Example usage
if __name__ == "__main__":
    # Simple conversion with default quality
    # convert_jpeg_to_avif(r"C:\Users\Admin\Downloads\webp", r"C:\Users\Admin\Downloads\face_images 1", quality=50)
    batch_convert_with_various_qualities(r"C:\Users\Admin\Downloads\webp", r"C:\Users\Admin\Downloads\face_images 1")


    
    # Or batch convert with different qualities
    # batch_convert_with_various_qualities("./input_images", "./output_avif")