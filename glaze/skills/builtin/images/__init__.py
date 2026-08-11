"""Image files: resize, convert, crop, annotate and inspect.

Complements :mod:`glaze.skills.builtin.vision`, which looks at the *screen*.
This one works on files on disk — the "make this smaller before I email it"
jobs that otherwise mean opening an editor.

Needs Pillow (``pip install 'glaze-agent[vision]'``). Every tool imports it
lazily, so the skill loads and reports itself unavailable rather than breaking
startup.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import have, require
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.timing import humanize_bytes
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext, ToolResult

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff", ".ico", ".heic"}


def _pillow() -> Any:
    return require("PIL", feature="image editing", extra="vision")


def _open(path: Path) -> Any:
    from PIL import Image, UnidentifiedImageError  # noqa: PLC0415

    try:
        return Image.open(path)
    except UnidentifiedImageError as exc:
        raise ToolExecutionError(f"{path.name} is not an image Pillow can read") from exc


class ImageInfoTool(Tool):
    name = "info"
    description = (
        "Dimensions, format, colour mode, file size and EXIF metadata of an image."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("images",)
    examples = ("how big is this photo?", "when was this picture taken?")

    class Args(ToolArgs):
        path: str
        include_exif: bool = True

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        _pillow()
        path = ctx.resolve_path(args.path)
        if not path.is_file():
            raise ToolExecutionError(f"{path} does not exist")

        def _inspect() -> dict[str, Any]:
            from PIL import ExifTags  # noqa: PLC0415

            with _open(path) as image:
                payload: dict[str, Any] = {
                    "path": str(path),
                    "format": image.format,
                    "mode": image.mode,
                    "width": image.width,
                    "height": image.height,
                    "megapixels": round(image.width * image.height / 1_000_000, 2),
                    "has_transparency": image.mode in ("RGBA", "LA", "P"),
                    "size_bytes": path.stat().st_size,
                }
                if args.include_exif:
                    raw = getattr(image, "_getexif", lambda: None)() or {}
                    exif = {}
                    for tag, value in raw.items():
                        name = ExifTags.TAGS.get(tag, str(tag))
                        if name in (
                            "DateTime", "DateTimeOriginal", "Make", "Model", "LensModel",
                            "FNumber", "ExposureTime", "ISOSpeedRatings", "FocalLength",
                            "Orientation", "Software",
                        ):
                            exif[name] = str(value)[:80]
                    payload["exif"] = exif
                return payload

        info = await to_thread(_inspect)
        info["size_human"] = humanize_bytes(info["size_bytes"])
        exif_lines = (
            "\n" + "\n".join(f"  {k}: {v}" for k, v in info.get("exif", {}).items())
            if info.get("exif")
            else ""
        )
        info["summary"] = (
            f"{path.name}: {info['width']}×{info['height']} {info['format']} "
            f"({info['size_human']}, {info['megapixels']} MP)" + exif_lines
        )
        return info


class ResizeImageTool(Tool):
    name = "resize"
    description = (
        "Resize an image. Give width or height alone to scale proportionally, or "
        "max_dimension to fit inside a box. Never enlarges unless allow_upscale."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    tags = ("images",)
    examples = ("make this photo smaller for email",)

    class Args(ToolArgs):
        path: str
        destination: str | None = Field(
            default=None, description="Defaults to <name>-resized.<ext> alongside the original."
        )
        width: int | None = Field(default=None, ge=1, le=20000)
        height: int | None = Field(default=None, ge=1, le=20000)
        max_dimension: int | None = Field(
            default=None, ge=1, le=20000, description="Fit within this on the longest side."
        )
        quality: int = Field(default=88, ge=1, le=100)
        allow_upscale: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> ToolResult:
        _pillow()
        source = ctx.resolve_path(args.path)
        if not source.is_file():
            raise ToolExecutionError(f"{source} does not exist")
        if not any((args.width, args.height, args.max_dimension)):
            raise ToolExecutionError("give width, height or max_dimension")

        destination = (
            ctx.resolve_path(args.destination)
            if args.destination
            else source.with_name(f"{source.stem}-resized{source.suffix}")
        )

        def _resize() -> dict[str, Any]:
            from PIL import Image  # noqa: PLC0415

            with _open(source) as image:
                original = (image.width, image.height)
                if args.max_dimension:
                    scale = args.max_dimension / max(image.width, image.height)
                    if scale >= 1 and not args.allow_upscale:
                        scale = 1.0
                    target = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
                elif args.width and args.height:
                    target = (args.width, args.height)
                elif args.width:
                    target = (args.width, max(1, round(image.height * args.width / image.width)))
                else:
                    target = (max(1, round(image.width * args.height / image.height)), args.height)

                if not args.allow_upscale and (target[0] > image.width or target[1] > image.height):
                    target = original

                resized = image.resize(target, Image.LANCZOS) if target != original else image.copy()
                destination.parent.mkdir(parents=True, exist_ok=True)
                save_args: dict[str, Any] = {}
                if destination.suffix.lower() in (".jpg", ".jpeg", ".webp"):
                    save_args["quality"] = args.quality
                    save_args["optimize"] = True
                    if resized.mode in ("RGBA", "P"):
                        resized = resized.convert("RGB")
                resized.save(destination, **save_args)
                return {"original": original, "new": target}

        result = await to_thread(_resize)
        before, after = source.stat().st_size, destination.stat().st_size
        return ToolResult.success(
            self.qualified_name,
            {
                "source": str(source),
                "destination": str(destination),
                "original_size": list(result["original"]),
                "new_size": list(result["new"]),
                "bytes_before": before,
                "bytes_after": after,
                "summary": f"{result['original'][0]}×{result['original'][1]} → "
                f"{result['new'][0]}×{result['new'][1]} "
                f"({humanize_bytes(before)} → {humanize_bytes(after)}) at {destination}",
            },
            artifacts=[str(destination)],
        )


class ConvertImageTool(Tool):
    name = "convert"
    description = "Convert an image to another format (png, jpeg, webp, gif, bmp, tiff)."
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    tags = ("images",)
    examples = ("convert this to a jpg",)

    class Args(ToolArgs):
        path: str
        to_format: Literal["png", "jpeg", "webp", "gif", "bmp", "tiff"]
        destination: str | None = None
        quality: int = Field(default=88, ge=1, le=100)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> ToolResult:
        _pillow()
        source = ctx.resolve_path(args.path)
        if not source.is_file():
            raise ToolExecutionError(f"{source} does not exist")
        suffix = ".jpg" if args.to_format == "jpeg" else f".{args.to_format}"
        destination = (
            ctx.resolve_path(args.destination)
            if args.destination
            else source.with_suffix(suffix)
        )

        def _convert() -> None:
            with _open(source) as image:
                converted = image
                # JPEG and BMP have no alpha channel; flatten onto white.
                if args.to_format in ("jpeg", "bmp") and image.mode in ("RGBA", "LA", "P"):
                    from PIL import Image  # noqa: PLC0415

                    background = Image.new("RGB", image.size, (255, 255, 255))
                    rgba = image.convert("RGBA")
                    background.paste(rgba, mask=rgba.split()[-1])
                    converted = background
                destination.parent.mkdir(parents=True, exist_ok=True)
                save_args = {"quality": args.quality} if args.to_format in ("jpeg", "webp") else {}
                converted.save(destination, format=args.to_format.upper(), **save_args)

        await to_thread(_convert)
        return ToolResult.success(
            self.qualified_name,
            {
                "source": str(source),
                "destination": str(destination),
                "format": args.to_format,
                "size": humanize_bytes(destination.stat().st_size),
                "summary": f"Converted {source.name} to {destination.name} "
                f"({humanize_bytes(destination.stat().st_size)}).",
            },
            artifacts=[str(destination)],
        )


class CropImageTool(Tool):
    name = "crop"
    description = "Crop an image to a rectangle, or to a centred square."
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    tags = ("images",)

    class Args(ToolArgs):
        path: str
        destination: str | None = None
        left: int = Field(default=0, ge=0)
        top: int = Field(default=0, ge=0)
        width: int | None = Field(default=None, ge=1)
        height: int | None = Field(default=None, ge=1)
        square: bool = Field(default=False, description="Centre-crop to a square instead.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> ToolResult:
        _pillow()
        source = ctx.resolve_path(args.path)
        if not source.is_file():
            raise ToolExecutionError(f"{source} does not exist")
        destination = (
            ctx.resolve_path(args.destination)
            if args.destination
            else source.with_name(f"{source.stem}-cropped{source.suffix}")
        )

        def _crop() -> tuple[int, int, int, int]:
            with _open(source) as image:
                if args.square:
                    side = min(image.width, image.height)
                    left = (image.width - side) // 2
                    top = (image.height - side) // 2
                    box = (left, top, left + side, top + side)
                else:
                    right = args.left + (args.width or image.width - args.left)
                    bottom = args.top + (args.height or image.height - args.top)
                    if args.left >= image.width or args.top >= image.height:
                        raise ToolExecutionError(
                            f"crop origin ({args.left}, {args.top}) is outside the "
                            f"{image.width}×{image.height} image"
                        )
                    box = (args.left, args.top, min(right, image.width), min(bottom, image.height))
                destination.parent.mkdir(parents=True, exist_ok=True)
                image.crop(box).save(destination)
                return box

        box = await to_thread(_crop)
        return ToolResult.success(
            self.qualified_name,
            {
                "destination": str(destination),
                "box": list(box),
                "summary": f"Cropped to {box[2] - box[0]}×{box[3] - box[1]} at {destination}.",
            },
            artifacts=[str(destination)],
        )


class RotateImageTool(Tool):
    name = "rotate"
    description = "Rotate or flip an image."
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    tags = ("images",)

    class Args(ToolArgs):
        path: str
        destination: str | None = None
        degrees: Literal[0, 90, 180, 270] = 90
        flip: Literal["none", "horizontal", "vertical"] = "none"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> ToolResult:
        _pillow()
        source = ctx.resolve_path(args.path)
        if not source.is_file():
            raise ToolExecutionError(f"{source} does not exist")
        destination = (
            ctx.resolve_path(args.destination)
            if args.destination
            else source.with_name(f"{source.stem}-rotated{source.suffix}")
        )

        def _rotate() -> None:
            from PIL import Image  # noqa: PLC0415

            with _open(source) as image:
                result = image
                if args.degrees:
                    # `expand` keeps the whole picture instead of clipping it.
                    result = result.rotate(-args.degrees, expand=True)
                if args.flip == "horizontal":
                    result = result.transpose(Image.FLIP_LEFT_RIGHT)
                elif args.flip == "vertical":
                    result = result.transpose(Image.FLIP_TOP_BOTTOM)
                destination.parent.mkdir(parents=True, exist_ok=True)
                result.save(destination)

        await to_thread(_rotate)
        return ToolResult.success(
            self.qualified_name,
            {
                "destination": str(destination),
                "summary": f"Rotated {args.degrees}°"
                + (f" and flipped {args.flip}" if args.flip != "none" else "")
                + f" → {destination}",
            },
            artifacts=[str(destination)],
        )


class ThumbnailTool(Tool):
    name = "thumbnail"
    description = "Make thumbnails for one image or a whole folder."
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    tags = ("images",)

    class Args(ToolArgs):
        path: str = Field(description="An image, or a directory of images.")
        size: int = Field(default=256, ge=16, le=2048)
        output_directory: str | None = Field(
            default=None, description="Defaults to a 'thumbnails' folder beside the source."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        _pillow()
        source = ctx.resolve_path(args.path)
        if not source.exists():
            raise ToolExecutionError(f"{source} does not exist")

        images = (
            [p for p in sorted(source.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES]
            if source.is_dir()
            else [source]
        )
        if not images:
            raise ToolExecutionError(f"no images found in {source}")

        output = (
            ctx.resolve_path(args.output_directory)
            if args.output_directory
            else (source if source.is_dir() else source.parent) / "thumbnails"
        )

        def _generate() -> list[str]:
            from PIL import Image  # noqa: PLC0415

            output.mkdir(parents=True, exist_ok=True)
            written = []
            for path in images:
                try:
                    with Image.open(path) as image:
                        copy = image.copy()
                        copy.thumbnail((args.size, args.size), Image.LANCZOS)
                        target = output / f"{path.stem}-thumb.png"
                        if copy.mode not in ("RGB", "RGBA"):
                            copy = copy.convert("RGB")
                        copy.save(target, "PNG")
                        written.append(str(target))
                except Exception:  # noqa: BLE001 - skip anything unreadable
                    continue
            return written

        written = await to_thread(_generate)
        return {
            "count": len(written),
            "output_directory": str(output),
            "thumbnails": written[:50],
            "summary": f"Created {len(written)} thumbnail(s) at {args.size}px in {output}.",
        }


class CompressImageTool(Tool):
    name = "compress"
    description = (
        "Reduce an image's file size while keeping its dimensions. Reports how "
        "much was saved."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    tags = ("images",)
    examples = ("this image is too big to email",)

    class Args(ToolArgs):
        path: str
        destination: str | None = None
        quality: int = Field(default=75, ge=1, le=100)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> ToolResult:
        _pillow()
        source = ctx.resolve_path(args.path)
        if not source.is_file():
            raise ToolExecutionError(f"{source} does not exist")
        destination = (
            ctx.resolve_path(args.destination)
            if args.destination
            else source.with_name(f"{source.stem}-compressed{source.suffix}")
        )

        def _compress() -> None:
            with _open(source) as image:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.suffix.lower() in (".jpg", ".jpeg", ".webp"):
                    converted = image.convert("RGB") if image.mode in ("RGBA", "P") else image
                    converted.save(destination, quality=args.quality, optimize=True)
                else:
                    image.save(destination, optimize=True)

        await to_thread(_compress)
        before, after = source.stat().st_size, destination.stat().st_size
        saved = (1 - after / before) * 100 if before else 0
        return ToolResult.success(
            self.qualified_name,
            {
                "destination": str(destination),
                "bytes_before": before,
                "bytes_after": after,
                "saved_percent": round(saved, 1),
                "summary": f"{humanize_bytes(before)} → {humanize_bytes(after)} "
                f"({saved:.0f}% smaller) at {destination}",
            },
            artifacts=[str(destination)],
        )


class ImagesSkill(Skill):
    """Edit image files without opening an editor."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="images",
            description="Inspect, resize, convert, crop, rotate, thumbnail and "
            "compress image files.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE}),
            examples=(
                "make this photo small enough to email",
                "convert these to jpg",
                "when was this picture taken?",
            ),
            requires=("Pillow",),
            extra="vision",
            tags=("images", "media"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            ImageInfoTool(),
            ResizeImageTool(),
            ConvertImageTool(),
            CropImageTool(),
            RotateImageTool(),
            ThumbnailTool(),
            CompressImageTool(),
        ]

    async def health(self) -> tuple[bool, str]:
        if have("PIL"):
            return True, "Pillow available"
        return False, "Pillow not installed (pip install 'glaze-agent[vision]')"


SKILL = ImagesSkill()

__all__ = ["SKILL", "ImagesSkill"]
