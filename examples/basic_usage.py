"""
Basic usage example for AntiAI library.

This example demonstrates:
- Encoding an image with protection
- Decoding a protected image
- Verifying protection
"""

from pathlib import Path

import numpy as np
from PIL import Image

from antiai import AntiAIEncoder, AntiAIDecoder, ProtectionVerifier


def create_sample_image(output_path: Path) -> None:
    """Create a sample image for demonstration."""
    # Create a colorful gradient image
    width, height = 800, 600
    image = np.zeros((height, width, 3), dtype=np.uint8)

    # Red to blue gradient
    for i in range(height):
        for j in range(width):
            image[i, j, 0] = int(255 * (1 - j / width))  # Red decreases
            image[i, j, 2] = int(255 * (j / width))  # Blue increases
            image[i, j, 1] = int(128 * (i / height))  # Green gradient

    Image.fromarray(image).save(output_path)
    print(f"✓ Created sample image: {output_path}")


def main():
    """Main example function."""
    print("=" * 70)
    print("AntiAI - Basic Usage Example")
    print("=" * 70)

    # Setup paths
    output_dir = Path("example_output")
    output_dir.mkdir(exist_ok=True)

    sample_image_path = output_dir / "sample.png"
    protected_image_path = output_dir / "sample_protected.antiAI"
    decoded_image_path = output_dir / "sample_decoded.png"

    # Step 1: Create sample image
    print("\n[Step 1] Creating sample image...")
    create_sample_image(sample_image_path)

    # Step 2: Encode image with protection
    print("\n[Step 2] Encoding image with AntiAI protection...")
    encoder = AntiAIEncoder(use_cuda=False)

    stats = encoder.encode(
        input_image=sample_image_path,
        output_path=protected_image_path,
        author="Miguel Rodriguez",
        protection_level=7,  # High protection
        title="Sample Artwork",
        description="A beautiful gradient demonstrating AntiAI protection",
        copyright_statement="© 2025 Miguel Rodriguez",
        license_type="All Rights Reserved",
    )

    print(f"✓ Protected image created: {protected_image_path}")
    print(f"  - File size: {stats['output_size_mb']:.2f} MB")
    print(f"  - Protection level: {stats['protection_level']}/10")
    print(f"  - PSNR: {stats['adversarial']['quality']['psnr_db']:.2f} dB")
    print(f"  - SSIM: {stats['adversarial']['quality']['ssim']:.4f}")

    # Step 3: Decode protected image
    print("\n[Step 3] Decoding protected image...")
    decoder = AntiAIDecoder(verify_integrity=True)

    image_array, metadata = decoder.decode(protected_image_path)

    print(f"✓ Image decoded successfully")
    print(f"  - Author: {metadata.author.name}")
    print(f"  - Title: {metadata.title}")
    print(f"  - Dimensions: {image_array.shape[1]}x{image_array.shape[0]}")
    print(f"  - Adversarial protection: {metadata.protection.adversarial}")
    print(f"  - Watermark: {metadata.protection.watermark}")

    # Save decoded image
    Image.fromarray(image_array).save(decoded_image_path)
    print(f"✓ Decoded image saved: {decoded_image_path}")

    # Step 4: Verify protection
    print("\n[Step 4] Verifying protection...")
    verifier = ProtectionVerifier()

    result = verifier.verify(protected_image_path)

    print(f"✓ Verification complete:")
    print(f"  - Authentic: {result['authentic']}")
    print(f"  - File integrity: {result['file_integrity']}")
    print(f"  - Adversarial: {result['protections']['adversarial']}")
    print(f"  - Watermark: {result['protections']['watermark']}")
    print(f"  - Tampering detected: {result['tampering_detected']}")

    if result["issues"]:
        print(f"  - Issues: {', '.join(result['issues'])}")

    print("\n" + "=" * 70)
    print("Example completed successfully!")
    print(f"Output files saved in: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
