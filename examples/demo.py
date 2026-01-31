#!/usr/bin/env python3
"""
AntiAI Demo - Interactive demonstration of image protection.

This script demonstrates all the key features of the AntiAI library:
1. Adversarial protection (confuses AI models)
2. Invisible watermarking (tracks ownership)
3. File encoding/decoding (.antiAI format)
4. Quality metrics and verification

Run with: python demo.py
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image

# Add color to terminal output
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_header(text: str) -> None:
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}{Colors.ENDC}\n")


def print_step(step: int, text: str) -> None:
    print(f"{Colors.CYAN}[Step {step}]{Colors.ENDC} {Colors.BOLD}{text}{Colors.ENDC}")


def print_success(text: str) -> None:
    print(f"  {Colors.GREEN}✓{Colors.ENDC} {text}")


def print_info(label: str, value: str) -> None:
    print(f"    {Colors.YELLOW}•{Colors.ENDC} {label}: {Colors.BOLD}{value}{Colors.ENDC}")


def print_warning(text: str) -> None:
    print(f"  {Colors.YELLOW}⚠{Colors.ENDC} {text}")


def create_test_image(width: int = 512, height: int = 512) -> np.ndarray:
    """Create a colorful test image with patterns."""
    image = np.zeros((height, width, 3), dtype=np.uint8)

    # Create a gradient background
    for y in range(height):
        for x in range(width):
            # Diagonal gradient
            image[y, x, 0] = int(255 * (x / width))           # Red
            image[y, x, 1] = int(255 * (y / height))          # Green
            image[y, x, 2] = int(255 * (1 - (x + y) / (width + height)))  # Blue

    # Add some geometric shapes for visual interest
    # Circle in center
    center_x, center_y = width // 2, height // 2
    radius = min(width, height) // 4
    for y in range(height):
        for x in range(width):
            if (x - center_x) ** 2 + (y - center_y) ** 2 < radius ** 2:
                image[y, x] = [255, 255, 255]  # White circle

    # Add a border
    border = 10
    image[:border, :] = [50, 50, 50]
    image[-border:, :] = [50, 50, 50]
    image[:, :border] = [50, 50, 50]
    image[:, -border:] = [50, 50, 50]

    return image


def demo_adversarial_protection():
    """Demonstrate adversarial protection standalone."""
    from antiai import AdversarialProtection

    print_header("Demo 1: Adversarial Protection")

    print("This protection adds imperceptible perturbations that confuse AI models.")
    print("The image looks the same to humans but AI sees noise/distortion.\n")

    # Create test image
    print_step(1, "Creating test image (512x512 RGB)...")
    image = create_test_image(512, 512)
    print_success("Test image created")

    # Apply protection at different strengths
    for strength in [3, 5, 8]:
        print_step(2, f"Applying adversarial protection (strength={strength})...")

        protector = AdversarialProtection(strength=strength, use_cuda=False)
        protected, metadata = protector.protect(image)

        print_success(f"Protection applied")
        print_info("Algorithm", metadata['algorithm'])
        print_info("Epsilon", f"{metadata['epsilon']:.4f}")
        print_info("Iterations", str(metadata['iterations']))
        print_info("PSNR", f"{metadata['quality']['psnr_db']:.2f} dB")
        print_info("SSIM", f"{metadata['quality']['ssim']:.4f}")
        print_info("Quality Level", metadata['quality']['quality_level'])
        print_info("Human Visible", "Yes" if metadata['quality']['human_visible'] else "No")

        # Save comparison
        output_dir = Path("demo_output")
        output_dir.mkdir(exist_ok=True)

        Image.fromarray(image).save(output_dir / "original.png")
        Image.fromarray(protected).save(output_dir / f"protected_strength_{strength}.png")

        # Create difference visualization (amplified)
        diff = np.abs(image.astype(float) - protected.astype(float))
        diff_amplified = np.clip(diff * 20, 0, 255).astype(np.uint8)  # 20x amplification
        Image.fromarray(diff_amplified).save(output_dir / f"difference_strength_{strength}.png")

        print_success(f"Saved to demo_output/protected_strength_{strength}.png")
        print()


def demo_watermark():
    """Demonstrate invisible watermarking."""
    from antiai import InvisibleWatermark

    print_header("Demo 2: Invisible Watermark")

    print("The watermark is embedded in frequency domain (DWT-DCT).")
    print("It survives compression, resizing, and can be extracted without the original.\n")

    # Create test image
    print_step(1, "Creating test image...")
    image = create_test_image(512, 512)
    print_success("Test image created")

    # Embed watermark
    print_step(2, "Embedding invisible watermark...")
    watermark_data = "Copyright_2025_MyCompany"

    watermarker = InvisibleWatermark(strength=0.15)
    marked, metadata = watermarker.embed(image, watermark_data)

    print_success("Watermark embedded")
    print_info("Algorithm", metadata['algorithm'])
    print_info("Strength", str(metadata['strength']))
    print_info("Wavelet", metadata['wavelet'])
    print_info("Data Length", f"{metadata['watermark_length']} characters")
    print_info("Bits Embedded", str(metadata['bits_embedded']))
    print_info("Hash (first 16)", metadata['watermark_hash'][:16] + "...")

    # Try to extract
    print_step(3, "Extracting watermark...")
    extracted = watermarker.extract(marked, expected_length=len(watermark_data))

    # Calculate similarity
    matches = sum(c1 == c2 for c1, c2 in zip(watermark_data, extracted))
    similarity = matches / len(watermark_data) * 100 if watermark_data else 0

    print_success("Watermark extracted")
    print_info("Original", watermark_data)
    print_info("Extracted", extracted[:30] + "..." if len(extracted) > 30 else extracted)
    print_info("Similarity", f"{similarity:.1f}%")

    # Save
    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)
    Image.fromarray(marked).save(output_dir / "watermarked.png")

    # Difference (amplified)
    diff = np.abs(image.astype(float) - marked.astype(float))
    diff_amplified = np.clip(diff * 50, 0, 255).astype(np.uint8)
    Image.fromarray(diff_amplified).save(output_dir / "watermark_difference.png")

    print_success("Saved to demo_output/watermarked.png")


def demo_full_pipeline():
    """Demonstrate complete encode/decode pipeline."""
    from antiai import AntiAIEncoder, AntiAIDecoder, ProtectionVerifier

    print_header("Demo 3: Complete Pipeline (.antiAI format)")

    print("The .antiAI format combines all protections in a single file:")
    print("  - Adversarial perturbation (anti-AI training)")
    print("  - Invisible watermark (ownership tracking)")
    print("  - Metadata (copyright, author, usage terms)")
    print("  - SHA-256 signature (integrity verification)\n")

    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)

    # Create and save test image
    print_step(1, "Creating source image...")
    image = create_test_image(800, 600)
    input_path = output_dir / "source_image.png"
    Image.fromarray(image).save(input_path)
    print_success(f"Source image saved: {input_path}")

    # Encode
    print_step(2, "Encoding to .antiAI format...")
    encoder = AntiAIEncoder(use_cuda=False)

    output_path = output_dir / "protected.antiAI"
    stats = encoder.encode(
        input_image=input_path,
        output_path=output_path,
        author="Demo User",
        protection_level=6,
        title="Demo Artwork",
        description="This is a demonstration of AntiAI protection",
        copyright_statement="© 2025 Demo User",
        license_type="All Rights Reserved",
        usage_terms="No AI training permitted. Contact author for licensing.",
    )

    print_success("Encoding complete!")
    print_info("Output", str(output_path))
    print_info("File Size", f"{stats['output_size_mb']:.2f} MB")
    print_info("Size Increase", f"+{stats['size_increase_percent']:.1f}%")
    print_info("Protection Level", f"{stats['protection_level']}/10")
    print_info("PSNR", f"{stats['adversarial']['quality']['psnr_db']:.2f} dB")
    print_info("SSIM", f"{stats['adversarial']['quality']['ssim']:.4f}")

    # Decode
    print_step(3, "Decoding .antiAI file...")
    decoder = AntiAIDecoder(verify_integrity=True)

    decoded_image, metadata = decoder.decode(output_path)

    print_success("Decoding complete!")
    print_info("Author", metadata.author.name)
    print_info("Title", metadata.title)
    print_info("Dimensions", f"{decoded_image.shape[1]}x{decoded_image.shape[0]}")
    print_info("Do Not Train", str(metadata.do_not_train))
    print_info("Adversarial", str(metadata.protection.adversarial))
    print_info("Watermark", str(metadata.protection.watermark))

    # Save decoded
    decoded_path = output_dir / "decoded.png"
    Image.fromarray(decoded_image).save(decoded_path)
    print_success(f"Decoded image saved: {decoded_path}")

    # Verify
    print_step(4, "Verifying protection integrity...")
    verifier = ProtectionVerifier()
    result = verifier.verify(output_path)

    if result['authentic']:
        print_success("File is AUTHENTIC and properly protected!")
    else:
        print_warning("Verification issues detected")

    print_info("File Integrity", "✓" if result['file_integrity'] else "✗")
    print_info("Format Valid", "✓" if result['format_valid'] else "✗")
    print_info("Metadata Valid", "✓" if result['metadata_valid'] else "✗")
    print_info("Tampering", "None detected" if not result['tampering_detected'] else "DETECTED!")

    if result['issues']:
        for issue in result['issues']:
            print_warning(issue)


def demo_batch_processing():
    """Demonstrate batch processing."""
    from antiai import AntiAIEncoder

    print_header("Demo 4: Batch Processing")

    print("Process multiple images at once with consistent settings.\n")

    output_dir = Path("demo_output/batch")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create multiple test images
    print_step(1, "Creating 3 test images...")
    input_files = []
    for i in range(3):
        img = create_test_image(400, 300)
        # Vary each image slightly
        img = np.clip(img.astype(int) + i * 30, 0, 255).astype(np.uint8)
        path = output_dir / f"batch_input_{i+1}.png"
        Image.fromarray(img).save(path)
        input_files.append(path)
        print_success(f"Created: {path.name}")

    # Batch encode
    print_step(2, "Batch encoding all images...")
    encoder = AntiAIEncoder(use_cuda=False)

    results = encoder.encode_batch(
        input_images=input_files,
        output_dir=output_dir / "protected",
        author="Batch Demo",
        protection_level=5,
    )

    # Summary
    successful = sum(1 for r in results if r.get('success', True))
    print_success(f"Batch complete: {successful}/{len(results)} successful")

    for i, result in enumerate(results, 1):
        if result.get('success', True):
            print_info(f"Image {i}", f"✓ {Path(result['output_file']).name}")
        else:
            print_warning(f"Image {i} failed: {result.get('error', 'Unknown')}")


def main():
    """Main demo entry point."""
    print(f"""
{Colors.BOLD}{Colors.HEADER}
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║     █████╗ ███╗   ██╗████████╗██╗     █████╗ ██╗              ║
    ║    ██╔══██╗████╗  ██║╚══██╔══╝██║    ██╔══██╗██║              ║
    ║    ███████║██╔██╗ ██║   ██║   ██║    ███████║██║              ║
    ║    ██╔══██║██║╚██╗██║   ██║   ██║    ██╔══██║██║              ║
    ║    ██║  ██║██║ ╚████║   ██║   ██║    ██║  ██║██║              ║
    ║    ╚═╝  ╚═╝╚═╝  ╚═══╝   ╚═╝   ╚═╝    ╚═╝  ╚═╝╚═╝              ║
    ║                                                               ║
    ║         Image Protection Against AI Training                  ║
    ║                     v0.1.0                                    ║
    ╚═══════════════════════════════════════════════════════════════╝
{Colors.ENDC}
    """)

    print("This demo will showcase all AntiAI features.\n")
    print("Select a demo to run:")
    print(f"  {Colors.CYAN}1{Colors.ENDC}) Adversarial Protection (anti-AI perturbations)")
    print(f"  {Colors.CYAN}2{Colors.ENDC}) Invisible Watermark (ownership tracking)")
    print(f"  {Colors.CYAN}3{Colors.ENDC}) Complete Pipeline (.antiAI format)")
    print(f"  {Colors.CYAN}4{Colors.ENDC}) Batch Processing")
    print(f"  {Colors.CYAN}5{Colors.ENDC}) Run ALL demos")
    print(f"  {Colors.CYAN}q{Colors.ENDC}) Quit\n")

    while True:
        try:
            choice = input(f"{Colors.BOLD}Enter choice (1-5 or q): {Colors.ENDC}").strip().lower()

            if choice == 'q':
                print("\nGoodbye!")
                break
            elif choice == '1':
                demo_adversarial_protection()
            elif choice == '2':
                demo_watermark()
            elif choice == '3':
                demo_full_pipeline()
            elif choice == '4':
                demo_batch_processing()
            elif choice == '5':
                demo_adversarial_protection()
                demo_watermark()
                demo_full_pipeline()
                demo_batch_processing()
            else:
                print(f"{Colors.RED}Invalid choice. Please enter 1-5 or q.{Colors.ENDC}")
                continue

            print(f"\n{Colors.GREEN}Demo complete! Output files in: demo_output/{Colors.ENDC}\n")

            cont = input("Run another demo? (y/n): ").strip().lower()
            if cont != 'y':
                print("\nGoodbye!")
                break

        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n{Colors.RED}Error: {e}{Colors.ENDC}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
