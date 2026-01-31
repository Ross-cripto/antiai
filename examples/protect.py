#!/usr/bin/env python3
"""
AntiAI - Protect your image against AI training.

Usage:
    python protect.py <input_image> [options]

Examples:
    python protect.py mi_foto.jpg
    python protect.py artwork.png --author "Mi Nombre" --level 8
    python protect.py foto.jpg --output mi_foto_protegida.antiAI
"""

import argparse
import sys
from pathlib import Path

from PIL import Image
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Protect your image against AI training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python protect.py mi_foto.jpg
  python protect.py artwork.png --author "Mi Nombre" --level 8
  python protect.py foto.jpg -o protegida.antiAI --level 10
        """
    )

    parser.add_argument("input", help="Input image path (jpg, png, etc.)")
    parser.add_argument("-o", "--output", help="Output .antiAI file path (default: <input>.antiAI)")
    parser.add_argument("-a", "--author", default="Anonymous", help="Author name (default: Anonymous)")
    parser.add_argument("-l", "--level", type=int, default=7, choices=range(1, 11),
                        help="Protection level 1-10 (default: 7)")
    parser.add_argument("-t", "--title", help="Image title")
    parser.add_argument("--decode", action="store_true", help="Decode .antiAI file instead of encoding")
    parser.add_argument("--compare", action="store_true", help="Save comparison images")
    parser.add_argument("--no-cuda", action="store_true", help="Disable CUDA (use CPU only)")

    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.exists():
        print(f"❌ Error: File not found: {input_path}")
        sys.exit(1)

    # Decode mode
    if args.decode:
        decode_file(input_path, args)
        return

    # Encode mode
    encode_file(input_path, args)


def encode_file(input_path: Path, args):
    """Encode image to .antiAI format."""
    from antiai import AntiAIEncoder

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_suffix(".antiAI")

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║                    AntiAI Protection                         ║
╚══════════════════════════════════════════════════════════════╝
""")

    print(f"📁 Input:  {input_path}")
    print(f"📁 Output: {output_path}")
    print(f"👤 Author: {args.author}")
    print(f"🛡️  Level:  {args.level}/10")
    print()

    # Load original for comparison
    original_image = np.array(Image.open(input_path).convert("RGB"))
    print(f"📐 Dimensions: {original_image.shape[1]}x{original_image.shape[0]}")
    print()

    # Encode
    print("⏳ Applying protection (this may take a moment)...")
    print()

    encoder = AntiAIEncoder(use_cuda=not args.no_cuda)

    stats = encoder.encode(
        input_image=input_path,
        output_path=output_path,
        author=args.author,
        protection_level=args.level,
        title=args.title or input_path.stem,
        description=f"Protected with AntiAI (level {args.level})",
        copyright_statement=f"© 2025 {args.author}",
        license_type="All Rights Reserved",
        usage_terms="No AI training permitted.",
    )

    # Results
    print("✅ Protection complete!")
    print()
    print("📊 Statistics:")
    print(f"   • File size: {stats['output_size_mb']:.2f} MB (+{stats['size_increase_percent']:.1f}%)")
    print(f"   • PSNR: {stats['adversarial']['quality']['psnr_db']:.2f} dB")
    print(f"   • SSIM: {stats['adversarial']['quality']['ssim']:.4f}")
    print(f"   • Quality: {stats['adversarial']['quality']['quality_level']}")

    human_visible = stats['adversarial']['quality']['human_visible']
    if human_visible:
        print(f"   • ⚠️  Changes may be slightly visible (high protection level)")
    else:
        print(f"   • 👁️  Changes imperceptible to humans")

    # Save comparison images if requested
    if args.compare:
        save_comparison(input_path, output_path, original_image, stats)

    print()
    print(f"🎉 Done! Protected file saved to: {output_path}")
    print()
    print("To decode later, run:")
    print(f"   python protect.py {output_path} --decode")


def decode_file(input_path: Path, args):
    """Decode .antiAI file back to image."""
    from antiai import AntiAIDecoder

    if input_path.suffix.lower() != ".antiai":
        print(f"⚠️  Warning: File doesn't have .antiAI extension")

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_suffix(".decoded.png")

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║                    AntiAI Decoder                            ║
╚══════════════════════════════════════════════════════════════╝
""")

    print(f"📁 Input:  {input_path}")
    print(f"📁 Output: {output_path}")
    print()

    # Decode
    print("⏳ Decoding...")

    decoder = AntiAIDecoder(verify_integrity=True)

    try:
        image_array, metadata = decoder.decode(input_path)
    except Exception as e:
        print(f"❌ Error decoding: {e}")
        sys.exit(1)

    # Save
    Image.fromarray(image_array).save(output_path)

    # Show metadata
    print("✅ Decoding complete!")
    print()
    print("📋 Metadata:")
    print(f"   • Author: {metadata.author.name if metadata.author else 'Unknown'}")
    print(f"   • Title: {metadata.title or 'Untitled'}")
    print(f"   • Dimensions: {image_array.shape[1]}x{image_array.shape[0]}")
    print(f"   • Do Not Train: {metadata.do_not_train}")
    print(f"   • Adversarial: {metadata.protection.adversarial}")
    print(f"   • Watermark: {metadata.protection.watermark}")

    if metadata.copyright:
        print(f"   • Copyright: {metadata.copyright.statement}")

    print()
    print(f"🎉 Done! Decoded image saved to: {output_path}")


def save_comparison(input_path: Path, output_path: Path, original: np.ndarray, stats: dict):
    """Save comparison images to visualize the protection."""
    from antiai import AntiAIDecoder

    output_dir = input_path.parent / "comparison"
    output_dir.mkdir(exist_ok=True)

    # Decode protected image
    decoder = AntiAIDecoder(verify_integrity=False)
    protected, _ = decoder.decode(output_path)

    # Save original
    Image.fromarray(original).save(output_dir / "1_original.png")

    # Save protected
    Image.fromarray(protected).save(output_dir / "2_protected.png")

    # Create and save difference (amplified 20x)
    diff = np.abs(original.astype(float) - protected.astype(float))
    diff_amplified = np.clip(diff * 20, 0, 255).astype(np.uint8)
    Image.fromarray(diff_amplified).save(output_dir / "3_difference_20x.png")

    # Create side-by-side comparison
    h, w = original.shape[:2]
    combined = np.zeros((h, w * 2 + 10, 3), dtype=np.uint8)
    combined[:, :w] = original
    combined[:, w+10:] = protected
    combined[:, w:w+10] = 128  # Gray separator
    Image.fromarray(combined).save(output_dir / "4_side_by_side.png")

    print()
    print(f"📸 Comparison images saved to: {output_dir}/")
    print("   • 1_original.png - Your original image")
    print("   • 2_protected.png - Protected image")
    print("   • 3_difference_20x.png - Differences (amplified 20x)")
    print("   • 4_side_by_side.png - Side by side comparison")


if __name__ == "__main__":
    main()
