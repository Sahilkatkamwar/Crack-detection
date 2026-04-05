import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
import json
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.spatial import distance


# ---------------- Configuration Class ----------------
class CrackDetectionConfig:
    def __init__(self):
        # Paths
        self.MODEL_PATH = r"D:/training program/models/crack_segmentation.h5"
        self.TEST_DIR = r"D:/training program/tests"
        self.OUTPUT_DIR = r"D:/training program/results"

        # Calibration & Units
        self.PIXEL_TO_MM = 0.26  # 1 pixel = 0.26 mm (adjust based on your camera setup)
        self.UNIT = 'mm'  # 'mm' or 'cm'

        # Detection Parameters
        self.CONFIDENCE_THRESHOLD = 0.5
        self.MIN_CRACK_AREA = 50  # minimum area in pixels to consider as crack
        self.MODEL_INPUT_SIZE = (128, 128)

        # Visualization Settings - IMPROVED
        self.HIGHLIGHT_METHOD = 'contour_fill'  # 'contour_fill', 'skeleton', 'mask_overlay'
        self.HIGHLIGHT_COLOR = (0, 0, 255)  # BGR format (Red)
        self.HIGHLIGHT_THICKNESS = 3  # For contour highlighting
        self.HIGHLIGHT_OPACITY = 0.6
        self.SHOW_TOTAL_LENGTH = True  # Show total crack length instead of individual
        self.SHOW_CRACK_ID = False  # Removed individual crack numbering

        # Processing Options
        self.BATCH_PROCESS = True
        self.SAVE_RESULTS = True
        self.GENERATE_REPORT = True
        self.APPLY_MORPHOLOGY = True
        self.USE_ADAPTIVE_THRESHOLD = False

        # Advanced Features
        self.CALCULATE_SEVERITY = True
        self.DETECT_CRACK_TYPE = True
        self.MEASURE_ORIENTATION = True

        # Precision improvements
        self.USE_GAUSSIAN_BLUR = True
        self.BLUR_KERNEL_SIZE = (3, 3)
        self.MORPHOLOGY_ITERATIONS = 2


# ---------------- Enhanced Functions ----------------
class CrackDetector:
    def __init__(self, config):
        self.config = config
        self.model = load_model(config.MODEL_PATH)
        self.results = []

        # Create output directory if it doesn't exist
        if config.SAVE_RESULTS and not os.path.exists(config.OUTPUT_DIR):
            os.makedirs(config.OUTPUT_DIR)

    def predict_mask(self, image):
        """Enhanced mask prediction with better preprocessing"""
        orig_h, orig_w = image.shape[:2]

        # Preprocessing for better accuracy
        img_processed = image.copy()

        # Apply Gaussian blur to reduce noise
        if self.config.USE_GAUSSIAN_BLUR:
            img_processed = cv2.GaussianBlur(img_processed, self.config.BLUR_KERNEL_SIZE, 0)

        if self.config.USE_ADAPTIVE_THRESHOLD:
            gray = cv2.cvtColor(img_processed, cv2.COLOR_BGR2GRAY)
            img_processed = cv2.adaptiveThreshold(gray, 255,
                                                  cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                  cv2.THRESH_BINARY, 11, 2)
            img_processed = cv2.cvtColor(img_processed, cv2.COLOR_GRAY2BGR)

        # Resize and normalize
        img_resized = cv2.resize(img_processed, self.config.MODEL_INPUT_SIZE) / 255.0
        img_input = np.expand_dims(img_resized, axis=0)

        # Predict
        pred_mask = self.model.predict(img_input, verbose=0)[0]
        pred_mask = (pred_mask > self.config.CONFIDENCE_THRESHOLD).astype(np.uint8) * 255

        # Resize back to original with better interpolation
        pred_mask = cv2.resize(pred_mask, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

        # Apply enhanced morphological operations
        if self.config.APPLY_MORPHOLOGY:
            # Use different kernel sizes for better results
            kernel_small = np.ones((3, 3), np.uint8)
            kernel_medium = np.ones((5, 5), np.uint8)

            # Close small gaps
            pred_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_CLOSE, kernel_medium,
                                         iterations=self.config.MORPHOLOGY_ITERATIONS)
            # Remove small noise
            pred_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_OPEN, kernel_small,
                                         iterations=1)
            # Dilate slightly to ensure connectivity
            pred_mask = cv2.dilate(pred_mask, kernel_small, iterations=1)

        return pred_mask

    def get_crack_skeleton(self, mask):
        """Extract skeleton of the crack for length measurement"""
        from skimage.morphology import skeletonize
        skeleton = skeletonize(mask // 255).astype(np.uint8) * 255
        return skeleton

    def measure_total_crack_length(self, mask):
        """Calculate total crack length using skeleton method"""
        skeleton = self.get_crack_skeleton(mask)
        skeleton_points = np.column_stack(np.where(skeleton > 0))

        if len(skeleton_points) <= 1:
            return 0

        # Calculate total skeleton length
        total_length = np.sum(skeleton > 0)  # Simple pixel count method

        # Convert to real-world units
        conversion = self.config.PIXEL_TO_MM if self.config.UNIT == 'mm' else self.config.PIXEL_TO_MM / 10
        total_length *= conversion

        return total_length

    def calculate_crack_coverage(self, mask, image_shape):
        """Calculate what percentage of image contains cracks"""
        total_pixels = image_shape[0] * image_shape[1]
        crack_pixels = np.sum(mask > 0)
        coverage_percent = (crack_pixels / total_pixels) * 100
        return coverage_percent

    def highlight_crack_improved(self, image, mask):
        """Improved crack highlighting without individual crack numbering"""
        # Create overlay
        overlay = image.copy()
        result_image = image.copy()

        # Different highlighting methods
        if self.config.HIGHLIGHT_METHOD == 'mask_overlay':
            # Direct mask overlay - most precise
            overlay[mask > 0] = self.config.HIGHLIGHT_COLOR
            result_image = cv2.addWeighted(image, 1 - self.config.HIGHLIGHT_OPACITY,
                                           overlay, self.config.HIGHLIGHT_OPACITY, 0)

        elif self.config.HIGHLIGHT_METHOD == 'contour_fill':
            # Find and fill contours - good balance of precision and visibility
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Filter out small contours
            valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= self.config.MIN_CRACK_AREA]

            if valid_contours:
                # Fill all contours at once
                cv2.fillPoly(overlay, valid_contours, self.config.HIGHLIGHT_COLOR)
                # Also draw contour outlines for better definition
                cv2.drawContours(overlay, valid_contours, -1, self.config.HIGHLIGHT_COLOR,
                                 self.config.HIGHLIGHT_THICKNESS)

            result_image = cv2.addWeighted(image, 1 - self.config.HIGHLIGHT_OPACITY,
                                           overlay, self.config.HIGHLIGHT_OPACITY, 0)

        elif self.config.HIGHLIGHT_METHOD == 'skeleton':
            # Skeleton-based highlighting - most accurate for crack structure
            skeleton = self.get_crack_skeleton(mask)

            # Dilate skeleton for better visibility
            kernel = np.ones((3, 3), np.uint8)
            skeleton_thick = cv2.dilate(skeleton, kernel, iterations=2)

            result_image[skeleton_thick > 0] = self.config.HIGHLIGHT_COLOR

        # Calculate overall statistics
        total_length = self.measure_total_crack_length(mask)
        coverage = self.calculate_crack_coverage(mask, image.shape)
        crack_area = np.sum(mask > 0) * (self.config.PIXEL_TO_MM ** 2)

        # Add summary text (instead of individual crack info)
        if self.config.SHOW_TOTAL_LENGTH and total_length > 0:
            summary_text = [
                f"Total Crack Length: {total_length:.1f} {self.config.UNIT}",
                f"Coverage: {coverage:.2f}%",
                f"Total Area: {crack_area:.1f} {self.config.UNIT}²"
            ]

            # Add text with background for better readability
            y_offset = 30
            for i, text in enumerate(summary_text):
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                # Background rectangle
                cv2.rectangle(result_image, (10, y_offset + i * 30 - 25),
                              (text_size[0] + 20, y_offset + i * 30 + 5), (0, 0, 0), -1)
                # Text
                cv2.putText(result_image, text, (15, y_offset + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Summary data
        crack_data = {
            'total_length': total_length,
            'total_area': crack_area,
            'coverage_percent': coverage,
            'detection_method': self.config.HIGHLIGHT_METHOD
        }

        return result_image, crack_data

    def process_batch(self, image_files):
        """Process multiple images in batch"""
        all_results = {}

        for img_name in image_files:
            img_path = os.path.join(self.config.TEST_DIR, img_name)
            image = cv2.imread(img_path)

            if image is None:
                print(f"⚠️ Cannot read image {img_name}")
                continue

            print(f"\n📸 Processing: {img_name}")

            # Detect cracks
            mask = self.predict_mask(image)
            highlighted, crack_data = self.highlight_crack_improved(image, mask)

            # Store results
            result = {
                'filename': img_name,
                'timestamp': datetime.now().isoformat(),
                'crack_data': crack_data,
                'config': {
                    'unit': self.config.UNIT,
                    'confidence': self.config.CONFIDENCE_THRESHOLD,
                    'method': self.config.HIGHLIGHT_METHOD
                }
            }

            all_results[img_name] = result

            # Print summary
            self.print_summary(img_name, crack_data)

            # Save results
            if self.config.SAVE_RESULTS:
                output_path = os.path.join(self.config.OUTPUT_DIR, f"result_{img_name}")
                cv2.imwrite(output_path, highlighted)
                print(f"💾 Saved: {output_path}")

            # Display
            cv2.imshow(f"Crack Detection - {img_name}", highlighted)
            key = cv2.waitKey(0)

            if key == 27:  # ESC to exit
                cv2.destroyAllWindows()
                break
            elif key == ord('s'):  # 's' to save current
                manual_save_path = os.path.join(self.config.OUTPUT_DIR, f"manual_{img_name}")
                cv2.imwrite(manual_save_path, highlighted)
                print(f"💾 Manually saved: {manual_save_path}")

            cv2.destroyAllWindows()

        # Generate report
        if self.config.GENERATE_REPORT:
            self.generate_report(all_results)

        return all_results

    def print_summary(self, img_name, crack_data):
        """Print summary for each image"""
        print(f"\n{'=' * 50}")
        print(f"📊 CRACK ANALYSIS - {img_name}")
        print(f"{'=' * 50}")
        print(f"Total crack length: {crack_data['total_length']:.2f} {self.config.UNIT}")
        print(f"Total crack area: {crack_data['total_area']:.2f} {self.config.UNIT}²")
        print(f"Image coverage: {crack_data['coverage_percent']:.2f}%")
        print(f"Detection method: {crack_data['detection_method']}")

    def generate_report(self, all_results):
        """Generate comprehensive report"""
        report_path = os.path.join(self.config.OUTPUT_DIR,
                                   f"crack_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

        with open(report_path, 'w') as f:
            json.dump(all_results, f, indent=4, default=str)

        print(f"\n📄 Report saved: {report_path}")


# ---------------- Interactive Menu ----------------
def interactive_menu(config):
    """Interactive menu to toggle settings"""
    while True:
        print(f"\n{'=' * 60}")
        print("⚙️  CRACK DETECTION SETTINGS")
        print(f"{'=' * 60}")
        print(f"1. Unit: {config.UNIT}")
        print(f"2. Confidence Threshold: {config.CONFIDENCE_THRESHOLD}")
        print(f"3. Highlight Method: {config.HIGHLIGHT_METHOD}")
        print(f"4. Min Crack Area: {config.MIN_CRACK_AREA} pixels")
        print(f"5. Highlight Opacity: {config.HIGHLIGHT_OPACITY}")
        print(f"6. Show Total Length: {config.SHOW_TOTAL_LENGTH}")
        print(f"7. Apply Morphology: {config.APPLY_MORPHOLOGY}")
        print(f"8. Use Gaussian Blur: {config.USE_GAUSSIAN_BLUR}")
        print(f"9. Save Results: {config.SAVE_RESULTS}")
        print(f"10. Pixel Calibration: {config.PIXEL_TO_MM} mm/pixel")

        print("\n0. Start Processing")
        print("Q. Quit")

        choice = input("\nEnter choice: ").strip().upper()

        if choice == '0':
            break
        elif choice == 'Q':
            return False
        elif choice == '1':
            config.UNIT = 'cm' if config.UNIT == 'mm' else 'mm'
        elif choice == '2':
            try:
                config.CONFIDENCE_THRESHOLD = float(input("Enter confidence (0-1): "))
            except ValueError:
                print("Invalid input!")
        elif choice == '3':
            methods = ['mask_overlay', 'contour_fill', 'skeleton']
            print("Methods:", ', '.join(methods))
            method = input("Enter method: ").strip().lower()
            if method in methods:
                config.HIGHLIGHT_METHOD = method
        elif choice == '4':
            try:
                config.MIN_CRACK_AREA = int(input("Enter minimum area (pixels): "))
            except ValueError:
                print("Invalid input!")
        elif choice == '5':
            try:
                config.HIGHLIGHT_OPACITY = float(input("Enter opacity (0-1): "))
            except ValueError:
                print("Invalid input!")
        elif choice == '6':
            config.SHOW_TOTAL_LENGTH = not config.SHOW_TOTAL_LENGTH
        elif choice == '7':
            config.APPLY_MORPHOLOGY = not config.APPLY_MORPHOLOGY
        elif choice == '8':
            config.USE_GAUSSIAN_BLUR = not config.USE_GAUSSIAN_BLUR
        elif choice == '9':
            config.SAVE_RESULTS = not config.SAVE_RESULTS
        elif choice == '10':
            try:
                config.PIXEL_TO_MM = float(input("Enter mm per pixel: "))
            except ValueError:
                print("Invalid input!")

    return True


# ---------------- Main Execution ----------------
if __name__ == "__main__":
    # Initialize configuration
    config = CrackDetectionConfig()

    # Show interactive menu
    if not interactive_menu(config):
        print("Exiting...")
        exit()

    # Initialize detector
    detector = CrackDetector(config)

    # Get all image files
    image_files = [f for f in os.listdir(config.TEST_DIR)
                   if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tiff'))]

    if not image_files:
        print(f"⚠️ No images found in {config.TEST_DIR}")
        exit()

    print(f"\n📁 Found {len(image_files)} images in {config.TEST_DIR}")

    # Process images
    if config.BATCH_PROCESS:
        results = detector.process_batch(image_files)
    else:
        # Process single image
        print("\nAvailable images:")
        for i, img in enumerate(image_files):
            print(f"{i + 1}. {img}")

        try:
            idx = int(input("\nSelect image number: ")) - 1
            if 0 <= idx < len(image_files):
                results = detector.process_batch([image_files[idx]])
            else:
                print("Invalid selection!")
        except ValueError:
            print("Invalid input!")

    print("\n✅ Processing complete!")