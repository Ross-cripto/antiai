"""
Advanced protection example for AntiAI library.

This example demonstrates:
- Custom protection configurations
- Batch processing
- Comparing protected vs original images
- Extracting and analyzing metadata
"""

from pathlib import Path

import numpy as np
from PIL import Image

from src import AntiAIDecoder, AntiAIEncoder, ProtectionVerifier
from src.protection import AdversarialConfig, AdversarialProtection
from src.detection import PerceptualHash
from src.utils.image_ops import calculate_psnr, calculate_ssim_simple


def create_test_images(output_dir: Path, count: int = 3) -> list[Path]:
    """Create multiple test images."""
    images = []

    for i in range(count):
        # Create different patterns
        image = np.zeros((512, 512, 3), dtype=np.uint8)

        if i == 0:
            # Gradient
            for j in range(512):
                image[:, j, :] = j * 255 // 512
        elif i == 1:
            # Checkerboard
            for y in range(0, 512, 64):
                for x in range(0, 512, 64):
                    if (x // 64 + y // 64) % 2 == 0:
                        image[y : y + 64, x : x + 64] = [255, 100, 50]
        else:
            # Random noise
            image = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)

        path = output_dir / f"test_image_{i}.png"
        Image.fromarray(image).save(path)
        images.append(path)

    return images


def demonstrate_custom_config():
    """Demonstrate custom adversarial configuration."""
    print("\n" + "=" * 70)
    print("Custom Adversarial Configuration")
    print("=" * 70)

    # Create custom config with high protection
    config = AdversarialConfig(strength=9, iterations=30, epsilon=0.045, device="cpu")

    protector = AdversarialProtection(config=config, use_cuda=False)

    # Test on sample image
    test_image = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    protected, metadata = protector.protect(test_image)

    print(f"✓ Custom protection applied:")
    print(f"  - Strength: {config.strength}/10")
    print(f"  - Iterations: {config.iterations}")
    print(f"  - Epsilon: {config.epsilon:.4f}")
    print(f"  - Quality: {metadata['quality']['quality_level']}")
    print(f"  - PSNR: {metadata['quality']['psnr_db']:.2f} dB")


def demonstrate_batch_processing(test_images: list[Path], output_dir: Path):
    """Demonstrate batch image processing."""
    print("\n" + "=" * 70)
    print("Batch Processing")
    print("=" * 70)

    encoder = AntiAIEncoder(use_cuda=False)

    batch_output_dir = output_dir / "batch_protected"
    batch_output_dir.mkdir(exist_ok=True)

    results = encoder.encode_batch(
        input_images=test_images,
        output_dir=batch_output_dir,
        author="Batch User",
        protection_level=6,
        description="Batch processed images",
    )

    print(f"✓ Batch processing complete:")
    print(f"  - Total images: {len(results)}")
    print(f"  - Successful: {sum(1 for r in results if r.get('success'))}")
    print(f"  - Failed: {sum(1 for r in results if not r.get('success'))}")

    for i, result in enumerate(results):
        if result.get("success"):
            print(
                f"  - Image {i+1}: {result['output_size_mb']:.2f} MB, "
                f"PSNR: {result['adversarial']['quality']['psnr_db']:.2f} dB"
            )


def demonstrate_image_comparison(original_path: Path, protected_path: Path):
    """Demonstrate comparing original and protected images."""
    print("\n" + "=" * 70)
    print("Image Comparison")
    print("=" * 70)

    # Load images
    original = np.array(Image.open(original_path))

    decoder = AntiAIDecoder()
    protected, metadata = decoder.decode(protected_path)

    # Calculate quality metrics
    psnr = calculate_psnr(original, protected)
    ssim = calculate_ssim_simple(original, protected)

    print(f"✓ Quality metrics:")
    print(f"  - PSNR: {psnr:.2f} dB")
    print(f"  - SSIM: {ssim:.4f}")
    print(
        f"  - Max pixel difference: {np.max(np.abs(original.astype(int) - protected.astype(int)))}"
    )
    print(
        f"  - Mean pixel difference: {np.mean(np.abs(original.astype(int) - protected.astype(int))):.2f}"
    )

    # Perceptual hashes
    hasher = PerceptualHash()
    hash_original = hasher.compute_phash(original)
    hash_protected = hasher.compute_phash(protected)

    similarity = hasher.similarity_score(hash_original, hash_protected)

    print(f"\n✓ Perceptual similarity:")
    print(f"  - Similarity score: {similarity:.2f}%")
    print(f"  - Hamming distance: {hasher.hamming_distance(hash_original, hash_protected)}")


def demonstrate_metadata_extraction(protected_path: Path):
    """Demonstrate extracting and analyzing metadata."""
    print("\n" + "=" * 70)
    print("Metadata Extraction")
    print("=" * 70)

    decoder = AntiAIDecoder()

    # Extract metadata only (faster)
    metadata = decoder.get_metadata_only(protected_path)

    print(f"✓ Metadata extracted:")
    print(f"  - Version: {metadata.version}")
    print(f"  - Author: {metadata.author.name if metadata.author else 'N/A'}")
    print(f"  - Title: {metadata.title or 'N/A'}")
    print(f"  - Created: {metadata.created_at}")
    print(f"  - Do not train: {metadata.do_not_train}")
    print(f"  - Do not scrape: {metadata.do_not_scrape}")

    print(f"\n✓ Protection details:")
    print(f"  - Adversarial: {metadata.protection.adversarial}")
    if metadata.protection.adversarial:
        print(f"    - Strength: {metadata.protection.adversarial_strength}/10")
    print(f"  - Watermark: {metadata.protection.watermark}")
    if metadata.protection.watermark:
        print(f"    - Hash: {metadata.protection.watermark_hash[:16]}...")

    # Display as JSON
    print(f"\n✓ Full metadata (JSON):")
    import json

    print(json.dumps(metadata.to_dict(), indent=2))


def main():
    """Main advanced example function."""
    print("=" * 70)
    print("AntiAI - Advanced Protection Example")
    print("=" * 70)

    output_dir = Path("advanced_example_output")
    output_dir.mkdir(exist_ok=True)

    # Create test images
    print("\n[1] Creating test images...")
    test_images = create_test_images(output_dir, count=3)
    print(f"✓ Created {len(test_images)} test images")

    # Demonstrate custom configuration
    demonstrate_custom_config()

    # Demonstrate batch processing
    demonstrate_batch_processing(test_images, output_dir)

    # Encode one image for comparison
    print("\n[2] Encoding single image for detailed analysis...")
    encoder = AntiAIEncoder(use_cuda=False)
    protected_path = output_dir / "detailed_protected.antiAI"

    encoder.encode(
        input_image=test_images[0],
        output_path=protected_path,
        author="Advanced User",
        protection_level=8,
        title="Detailed Analysis Image",
    )

    # Demonstrate comparisons
    demonstrate_image_comparison(test_images[0], protected_path)

    # Demonstrate metadata extraction
    demonstrate_metadata_extraction(protected_path)

    # Verify all protected images
    print("\n" + "=" * 70)
    print("Verification Summary")
    print("=" * 70)

    verifier = ProtectionVerifier()
    protected_files = list(output_dir.glob("**/*.antiAI"))

    print(f"Found {len(protected_files)} protected files")

    for pf in protected_files[:5]:  # Limit to first 5
        result = verifier.verify(pf)
        status = "✓" if result["authentic"] else "✗"
        print(f"  {status} {pf.name}: authentic={result['authentic']}")

    print("\n" + "=" * 70)
    print("Advanced example completed!")
    print(f"Output files saved in: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
