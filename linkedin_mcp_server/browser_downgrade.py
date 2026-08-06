"""Refuse to open a profile with a browser older than the one that wrote it.

Chromium records its own version in ``<user-data-dir>/Last Version`` on every
run and treats a later launch by an older binary as a downgrade
(``downgrade_manager.cc``). It does not stop there on macOS or Linux -- it
carries on and lets each store decide for itself. That is the failure mode this
module exists to prevent: a store whose *compatible* version has been raised
past what the older binary accepts is rejected with ``INIT_TOO_NEW`` and the
browser simply runs without it. Cookies are such a store, so the visible symptom
is a session that was never invalid disappearing, followed by a login nobody
asked for.

Measured, and worth keeping because it explains why the check is stricter than
Chromium's own: bundled Chromium 148 opened a profile last written by Chrome 150
with cookies, Local Storage, IndexedDB and Cache Storage all intact, because
Chrome 150 marks its Web Data schema as compatible back that far. It also
*rewrote* the version markers on the way out. So the compatibility is real, and
it is a snapshot -- it holds until one store raises its floor, and nothing warns
when that happens.

Every answer here fails open. Being unable to read a marker, name the binary or
parse a version is not evidence of a downgrade, and refusing to start a browser
on the strength of a missing file would turn a guard into an outage.

That choice costs more than it looks like it does, and the cost belongs here
rather than in a reviewer's head. Failing open once is not "we will catch it
next time": the older browser runs, and on its way out it rewrites `Last
Version` down to its own number (measured -- a launch on a profile marked
`1.0.0.0` left it reading `148.0.7778.96`). The evidence is gone, so every later
launch sees no downgrade even after whatever made the version unreadable is
fixed. It is still the right trade, because the alternative refuses working
setups on the strength of not knowing, but the guard is one-shot per profile
and nothing downstream can recover it.
"""

import logging
import re
import subprocess
from pathlib import Path
from typing import NamedTuple

from linkedin_mcp_server.exceptions import BrowserDowngradeError

logger = logging.getLogger(__name__)

#: Written by Chromium itself, directly inside the profile directory, with a
#: space in the name and no extension. Not one of ours, so it is never created
#: or removed here -- only read.
LAST_VERSION_FILE = "Last Version"

#: A binary that will not answer ``--version`` must not hold up the launch.
#: Generous rather than tight: the measured cost is ~35 ms warm, and the only
#: thing a low bound would buy is a false "unknown" on a loaded machine.
_VERSION_TIMEOUT_SECONDS = 15.0

#: Three components at minimum, so a two-part build suffix ("built on Debian
#: 10.9") cannot be mistaken for a version. Real values have four:
#: ``148.0.7778.96``.
#:
#: Anchored to whitespace or the start of the line, which is the part that stops
#: the guard failing *closed*. A `CHROME_PATH` launcher script announcing itself
#: as `Chromium launcher v1.2.3` before it execs a browser would otherwise be
#: read as version `1.2.3` of a product called `Chromium launcher v` -- older
#: than every profile, and named plausibly enough to be compared. The user is
#: then told to run a newer browser, which is exactly what they were doing.
#: A version glued to a preceding word is not a version, so it is not one here.
_VERSION = re.compile(r"(?:^|(?<=\s))\d+(?:\.\d+){2,}")

#: Product-name prefixes whose version numbers track Chromium milestones, and
#: which are therefore comparable against a `Last Version` that carries no
#: product of its own.
#:
#: Chromium forks number themselves their own way: Vivaldi is on 7.x, and Edge
#: puts a build number an order of magnitude below Chrome's under the same
#: major. Pointing `CHROME_PATH` at either, against a profile the bundled
#: browser wrote, reads as a downgrade of hundreds of versions. It is not one,
#: and the message it would produce asks for something no build of that
#: browser will ever satisfy.
#:
#: This identifies the *running* binary, which is all `--version` can tell us,
#: and that bounds the rule: a profile written by a fork and then opened by the
#: bundled browser is still refused, because `Last Version` names no product.
#: That case is not repairable from here. Mixing two products over one profile
#: directory is outside what this server supports, and the error says to run
#: whichever browser produced that number again, which is the way out.
#:
#: An unrecognised name costs the guard, never a false refusal, which is the
#: right direction to be wrong in. Measured strings behind each entry:
#: `Chromium 151.0.7922.71 built on Debian GNU/Linux 12`, `Google Chrome
#: 150.0.7871.189`, `Google Chrome for Testing 148.0.7778.96` (the bundled
#: browser *and* the headless shell print this one).
_COMPARABLE_PRODUCTS = ("chromium", "google chrome", "chrome")


class BrowserBuild(NamedTuple):
    """What a binary says it is: the product name and the version beside it."""

    product: str
    version: tuple[int, ...]


def _the_line_that_should_carry_it(text: str) -> str:
    """The first non-empty line of *text*, which is where a browser answers.

    Everything after it is out of scope on purpose. A wrapper script that says
    something before handing over would otherwise donate both the number and
    the product name to the parse, and the guard would compare a banner. Kept
    to one line, a banner simply means no version is found, and not knowing
    lets the launch proceed -- the direction this module is meant to fail in.
    """
    for line in text.splitlines():
        if line.strip():
            return line
    return ""


def parse_version(text: str) -> tuple[int, ...] | None:
    """The first dotted version on *text*'s first line, as a comparable tuple.

    The first rather than the last, and the difference is load-bearing on
    Linux. Distribution builds append their own build host: `Chromium
    90.0.4430.212 built on Debian 10.9, running on Debian 10.9` is harmless
    because two components do not match, but a three-part release number in
    that suffix -- an Ubuntu point release, say -- would be picked up as the
    browser version and read as a downgrade against every profile. No real
    product name carries a version ahead of its own, so the leading match is
    the safe end to take.

    The same parser reads the ``Last Version`` file, which holds the bare
    number on one line, where first and last are the same thing.
    """
    build = parse_build(text)
    return None if build is None else build.version


def parse_build(text: str) -> BrowserBuild | None:
    """A ``--version`` line split into the product name and the version."""
    line = _the_line_that_should_carry_it(text)
    match = _VERSION.search(line)
    if match is None:
        return None
    return BrowserBuild(
        product=line[: match.start()].strip(),
        version=tuple(int(part) for part in match.group().split(".")),
    )


def is_comparable(product: str) -> bool:
    """Whether *product* numbers itself the way ``Last Version`` is numbered."""
    name = product.strip().lower()
    return any(name.startswith(prefix) for prefix in _COMPARABLE_PRODUCTS)


def profile_was_written_by(profile_dir: Path) -> tuple[int, ...] | None:
    """The version Chromium last recorded in *profile_dir*, if it said."""
    marker = profile_dir / LAST_VERSION_FILE
    try:
        recorded = marker.read_text(encoding="utf-8", errors="replace")
    except OSError:
        # Absent on a profile no browser has opened yet, which is the ordinary
        # first run and not worth a log line above debug.
        return None
    version = parse_version(recorded)
    if version is None:
        logger.debug(
            "Unreadable %s in %s: %r", LAST_VERSION_FILE, profile_dir, recorded
        )
    return version


def version_of(executable: str) -> BrowserBuild | None:
    """What ``executable --version`` reports, or None if it will not say.

    Asked of the binary rather than read from Playwright's ``browsers.json``,
    which records what the *manifest* says should be installed. Those disagree
    exactly when it matters: a half-finished or hand-copied install leaves the
    manifest describing a revision the directory does not hold, and the binary
    is the thing that is going to open the profile.

    Windows is the known blind spot, twice over. ``chrome.exe --version`` writes
    nothing to stdout there, so this returns None and the launch proceeds
    unguarded; and the timeout below is not a bound there either, because
    CPython's ``run()`` follows the kill with an unbounded ``communicate()`` on
    Windows, so a ``.bat`` wrapper that spawns a detached child holding the
    stdout pipe waits for that child rather than for us. On POSIX the same path
    is a plain ``wait()`` on the killed process and the bound holds.
    """
    try:
        finished = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            # `text=True` decodes strictly, and a `CHROME_PATH` wrapper is free
            # to emit whatever bytes it likes. A `UnicodeDecodeError` is neither
            # an `OSError` nor a `SubprocessError`, so it would escape the guard
            # entirely and kill the launch -- the opposite of failing open.
            errors="replace",
            # Never the parent's stdin. Under the stdio transport that handle is
            # the JSON-RPC channel, and a wrapper script that reads a line would
            # eat an MCP message on its way past and then block until the
            # timeout below.
            stdin=subprocess.DEVNULL,
            timeout=_VERSION_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Could not ask %s for its version: %s", executable, exc)
        return None

    build = parse_build(finished.stdout)
    if build is None:
        logger.debug(
            "No version in the output of %s --version: %r",
            executable,
            finished.stdout.strip()[:200],
        )
    return build


def refuse_a_downgrade(profile_dir: Path, executable: str | None) -> None:
    """Raise if *executable* is older than the browser that last wrote *profile_dir*.

    A forward update is allowed and always has been: Chromium migrates a profile
    it opens, and refusing that would make every browser upgrade a manual step.
    Only the other direction is refused.

    The whole version is compared, not the major. Chrome's own downgrade
    detection compares the full version, and the schema floors that make a
    downgrade lossy are raised on point releases as readily as on majors, so a
    major-only rule would wave through the case it is meant to catch.

    Only within one product line, though. ``Last Version`` records a number and
    no product, so a comparison across two products compares two different
    numbering schemes and means nothing. See :data:`_COMPARABLE_PRODUCTS`.
    """
    if executable is None:
        return

    written_by = profile_was_written_by(profile_dir)
    if written_by is None:
        return

    # Only once there is something to compare against. On a fresh profile this
    # skips the subprocess entirely rather than spending it to learn nothing.
    about_to_run = version_of(executable)
    if about_to_run is None:
        return

    if not is_comparable(about_to_run.product):
        logger.info(
            "Not checking %s %s against this profile's recorded %s: the number "
            "in Last Version carries no product, and only Chrome-family "
            "versions can be compared against it.",
            about_to_run.product,
            _render(about_to_run.version),
            _render(written_by),
        )
        return

    if about_to_run.version >= written_by:
        return

    raise BrowserDowngradeError(
        profile_version=_render(written_by),
        browser_version=_render(about_to_run.version),
        browser_product=about_to_run.product,
        profile_dir=profile_dir,
    )


def _render(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)
