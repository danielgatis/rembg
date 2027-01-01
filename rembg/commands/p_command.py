import json
import pathlib
import sys
import threading
import time
from typing import Any, cast

import click
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from ..bg import remove
from ..image_formats import (
    HEIF_MISSING_MESSAGE,
    is_heif_extension,
    register_heif_support,
)
from ..session_factory import new_session
from ..sessions import sessions, sessions_names


def _is_image(path: pathlib.Path, *, warn: bool = True) -> bool:
    """Whether Pillow recognises `path` as an image, reading only its header.

    Files Pillow cannot identify or read are skipped. Any other error (a
    decompression bomb, say) counts as an image so that `remove` reports it
    instead of the file being skipped without a word.
    """
    heif_ready = register_heif_support()
    try:
        with Image.open(path):
            return True
    except UnidentifiedImageError:
        if warn and not heif_ready and is_heif_extension(path.name):
            _print(
                f"warning: skipping '{path.name}' — {HEIF_MISSING_MESSAGE}", err=True
            )
        return False
    except OSError:
        return False
    except Exception:
        return True


def _print(message: str, *, err: bool = False) -> None:
    """Print a message, escaping the characters that the stream cannot encode.

    File names can hold any character, or bytes that are not valid text, and a
    name that cannot be printed must not stop the batch.
    """
    stream = sys.stderr if err else sys.stdout
    try:
        print(message, file=stream)
    except UnicodeEncodeError:
        encoding = stream.encoding
        print(
            message.encode(encoding, "backslashreplace").decode(encoding),
            file=stream,
        )


def _billable_count(inputs: list[pathlib.Path], output: pathlib.Path) -> int:
    """Count inputs that would actually reach the model.

    Mirrors the skips in `process`: directories, non-images, and inputs whose
    output already exists are never sent, so counting the raw glob would
    overstate the cost.
    """
    count = 0
    for each_input in inputs:
        if each_input.is_dir():
            continue
        if not _is_image(each_input, warn=False):
            continue
        if (output / each_input.name).with_suffix(".png").exists():
            continue
        count += 1
    return count


def _confirm_usage_cost(
    model: str,
    inputs: list[pathlib.Path],
    output: pathlib.Path,
    watch: bool,
    accept_usage_cost: bool,
) -> None:
    """Warn before a billed batch, and confirm unless the cost was accepted.

    Non-interactive runs must pass --accept-usage-cost. Prompting would hang a
    pipeline, and proceeding on its own would spend the user's money with no
    way to decline.
    """
    if watch:
        click.echo(
            f"Warning: '{model}' bills per image and --watch has no fixed end. "
            "Every file added to the folder will be sent and charged.",
            err=True,
        )
    else:
        count = _billable_count(inputs, output)
        if count == 0:
            return
        click.echo(
            f"Warning: '{model}' bills per image. "
            f"This run will send {count} image{'s' if count != 1 else ''} "
            "to a remote service.",
            err=True,
        )

    if accept_usage_cost:
        return

    if not sys.stdin.isatty():
        click.echo(
            "Refusing to run unattended. Pass --accept-usage-cost to proceed.",
            err=True,
        )
        raise click.Abort()

    if not click.confirm("Continue?", default=False, err=True):
        raise click.Abort()


@click.command(
    name="p",
    help="for a folder as input",
)
@click.option(
    "-m",
    "--model",
    default="bria-rmbg",
    type=click.Choice(sessions_names),
    show_default=True,
    show_choices=True,
    help="model name",
)
@click.option(
    "-a",
    "--alpha-matting",
    is_flag=True,
    show_default=True,
    help="use alpha matting",
)
@click.option(
    "-af",
    "--alpha-matting-foreground-threshold",
    default=240,
    type=int,
    show_default=True,
    help="trimap fg threshold",
)
@click.option(
    "-ab",
    "--alpha-matting-background-threshold",
    default=10,
    type=int,
    show_default=True,
    help="trimap bg threshold",
)
@click.option(
    "-ae",
    "--alpha-matting-erode-size",
    default=10,
    type=int,
    show_default=True,
    help="erode size",
)
@click.option(
    "-om",
    "--only-mask",
    is_flag=True,
    show_default=True,
    help="output only the mask",
)
@click.option(
    "-ppm",
    "--post-process-mask",
    is_flag=True,
    show_default=True,
    help="post process the mask",
)
@click.option(
    "-dc",
    "--decontaminate",
    is_flag=True,
    show_default=True,
    help="remove the background color fringing left on soft edges",
)
@click.option(
    "-vm",
    "--vitmatte",
    is_flag=True,
    show_default=True,
    help="refine the edges with ViTMatte, recovering more fine detail than -a",
)
@click.option(
    "-w",
    "--watch",
    default=False,
    is_flag=True,
    show_default=True,
    help="watches a folder for changes",
)
@click.option(
    "-d",
    "--delete_input",
    default=False,
    is_flag=True,
    show_default=True,
    help="delete input file after processing",
)
@click.option(
    "--accept-usage-cost",
    default=False,
    is_flag=True,
    show_default=True,
    help="proceed without confirming for models that bill per image",
)
@click.option(
    "-bgc",
    "--bgcolor",
    default=(0, 0, 0, 0),
    type=(int, int, int, int),
    nargs=4,
    help="Background color (R G B A) to replace the removed background with",
)
@click.option("-x", "--extras", type=str)
@click.argument(
    "input",
    type=click.Path(
        exists=True,
        path_type=pathlib.Path,
        file_okay=False,
        dir_okay=True,
        readable=True,
    ),
)
@click.argument(
    "output",
    type=click.Path(
        exists=False,
        path_type=pathlib.Path,
        file_okay=False,
        dir_okay=True,
        writable=True,
    ),
)
def p_command(
    model: str,
    extras: str,
    input: pathlib.Path,
    output: pathlib.Path,
    watch: bool,
    delete_input: bool,
    accept_usage_cost: bool,
    **kwargs: Any,
) -> None:
    """
    Command-line interface (CLI) program for performing background removal on images in
    a folder.

    This program takes a folder as input and uses a specified model to remove the
    background from the images in the folder.
    It provides various options for configuration, such as choosing the model, enabling
    alpha matting, setting trimap thresholds, erode size, etc.
    Additional options include outputting only the mask and post-processing the mask.
    The program can also watch the input folder for changes and automatically process
    new images.
    The resulting images with the background removed are saved in the specified output
    folder.

    Parameters:
        model (str): The name of the model to use for background removal.
        extras (str): Additional options in JSON format.
        input (pathlib.Path): The path to the input folder.
        output (pathlib.Path): The path to the output folder.
        watch (bool): Whether to watch the input folder for changes.
        delete_input (bool): Whether to delete the input file after processing.
        accept_usage_cost (bool): Proceed without confirming for models that bill per
            image.
        **kwargs: Additional keyword arguments.

    Returns:
        None
    """
    if extras:
        try:
            kwargs.update(json.loads(extras))
        except Exception as e:
            raise click.BadParameter("extras must be a valid JSON string") from e

    session = new_session(model, **kwargs)
    # Which input each output of this run was made from.
    sources: dict[pathlib.Path, pathlib.Path] = {}
    failed: list[pathlib.Path] = []

    def process(each_input: pathlib.Path) -> None:
        try:
            if not _is_image(each_input):
                return

            each_output = (output / each_input.name).with_suffix(".png")
            each_output.parents[0].mkdir(parents=True, exist_ok=True)

            if not each_output.exists():
                each_output.write_bytes(
                    cast(
                        bytes,
                        remove(each_input.read_bytes(), session=session, **kwargs),
                    )
                )
                sources[each_output] = each_input

                if watch:
                    _print(
                        f"processed: {each_input.absolute()} -> "
                        f"{each_output.absolute()}"
                    )

                if delete_input:
                    each_input.unlink()
            elif each_output.samefile(each_input):
                return
            elif delete_input:
                # The output was written by an earlier run or by another input
                # with the same name (in another subfolder, or with another
                # extension). This input was not processed, so keep it.
                _print(
                    f"skipped: {each_input.absolute()} -> {each_output.absolute()} "
                    "already exists, input kept"
                )
            elif sources.get(each_output, each_input) != each_input:
                # Outputs are not sorted into subfolders, so inputs with the
                # same name share one output and only the first gets a cutout.
                _print(
                    f"skipped: {each_input.absolute()} -> {each_output.absolute()} "
                    f"was already made from {sources[each_output].absolute()}"
                )

        except Exception as e:
            failed.append(each_input)
            _print(f"failed: {each_input.absolute()}: {e!r}")

    inputs = list(input.glob("**/*"))
    initial_inputs = set(inputs)

    if sessions[model].has_usage_cost():
        _confirm_usage_cost(model, inputs, output, watch, accept_usage_cost)

    inputs_tqdm = inputs if watch else tqdm(inputs)

    for each_input in inputs_tqdm:
        if not each_input.is_dir():
            process(each_input)

    # A watch has no end result: a file still being copied fails at first.
    if failed and not watch:
        sys.exit(1)

    if watch:
        should_watch = True
        observer = Observer()
        # The observer thread and the catch-up pass below both process files.
        process_lock = threading.Lock()

        # Only creations, writes and renames can produce a new image to
        # process. Every other event (deleted, opened, closed, ...) is left to
        # FileSystemEventHandler's no-op defaults. That includes the "opened"
        # and "closed_no_write" events Linux reports when process() reads a
        # file, which would otherwise check the same file again and again.
        class EventHandler(FileSystemEventHandler):
            def on_created(self, event: FileSystemEvent) -> None:
                self._handle(event, event.src_path)

            def on_modified(self, event: FileSystemEvent) -> None:
                self._handle(event, event.src_path)

            def on_moved(self, event: FileSystemEvent) -> None:
                # After a rename the old path no longer exists.
                self._handle(event, event.dest_path)

            def _handle(self, event: FileSystemEvent, event_path: str | bytes) -> None:
                if event.is_directory or not event_path:
                    return

                path = pathlib.Path(cast(str, event_path))
                if not path.exists():
                    return

                if path.name == "stop.txt" and path.parent.samefile(input):
                    nonlocal should_watch
                    should_watch = False
                    path.unlink()
                    return

                with process_lock:
                    process(path)

        event_handler = EventHandler()
        # Recursive like the first batch, which includes subfolders.
        observer.schedule(event_handler, str(input), recursive=True)
        observer.start()

        try:
            # Files added while the first batch was running came before the
            # observer, so no event reports them.
            for each_input in list(input.glob("**/*")):
                each_output = (output / each_input.name).with_suffix(".png")
                if (
                    not each_input.is_dir()
                    and each_input not in initial_inputs
                    and not each_output.exists()
                ):
                    with process_lock:
                        process(each_input)

            while should_watch:
                time.sleep(1)

        finally:
            observer.stop()
            observer.join()
