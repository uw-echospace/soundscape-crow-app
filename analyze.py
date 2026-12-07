import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import wave
from collections import defaultdict

import numpy as np
import soxr
from ai_edge_litert.interpreter import Interpreter
from ai_edge_litert.tools import flatbuffer_utils

# BirdNET filter location
STUDY_LATITUDE = 47.61
STUDY_LONGITUDE = -122.33

BIRD_MODEL_FOLDER = "BirdNET"
BIRD_MIN_CONFIDENCE = 0.5
BIRD_LOCATION_FILTER_THRESHOLD = 0.03

BAT_MODEL_FOLDER = "BattyBirdNET"
BAT_MIN_CONFIDENCE = 0.7
BAT_MIN_RECORDING_RATE = 96000

# Models

BIRDNET_MODEL = "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"
BIRDNET_LABELS = "BirdNET_GLOBAL_6K_V2.4_Labels.txt"
BIRDNET_MDATA_MODEL = "BirdNET_GLOBAL_6K_V2.4_MData_Model_FP16.tflite"
BAT_CLASSIFIER = "BattyBirdNET-USA-WEST-256kHz.tflite"
BAT_LABELS = "BattyBirdNET-USA-WEST-256kHz_Labels.txt"

CHUNK_SAMPLES = 144000
BIRD_RATE = 48000
BAT_RATE = 256000
BATCH_SIZE = 8

PHOTO_MAX_DISTANCE_M = 100
PHOTO_FILES = {"location": "LOCATION_PHOTO", "reference": "REFERENCE_PHOTO"}
READ_BLOCK_SECONDS = 10

SLUG_PATTERN = re.compile(r"^[A-Za-z0-9-]+$")
COMMENT_TIME_PATTERN = re.compile(r"Recorded at (\d\d):(\d\d):(\d\d) (\d\d)/(\d\d)/(\d{4}) \(UTC(?:([+-]\d{1,2})(?::(\d\d))?)?\)")
FILENAME_TIME_PATTERN = re.compile(r"(\d{8})_(\d{6})")
DEVICE_PATTERN = re.compile(r"by AudioMoth ([0-9A-F]{16})")
GAIN_PATTERN = re.compile(r"at ([a-z-]+) gain")
BATTERY_PATTERN = re.compile(r"battery was (less than |greater than )?(\d+\.\d+)V")
TEMPERATURE_PATTERN = re.compile(r"temperature was (-?\d+\.\d+)C")
STOP_PATTERN = re.compile(r"[Rr]ecording (?:stopped|cancelled)[^.]*? due to ([^.]+)")


def auto_threads():
    return max(1, (os.cpu_count() or 2) // 2)


def emit(**message):
    print(json.dumps(message), flush=True)


def flat_sigmoid(x):
    return 1 / (1.0 + np.exp(-np.clip(x, -15, 15)))


def read_labels(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


# Filter only species
def is_species_label(label):
    return len(label.split("_")[0].split(" ")) >= 2


class Models:

    def __init__(self, models_dir, threads):
        path = lambda name: os.path.join(models_dir, name)

        self.bird_labels = read_labels(path(BIRDNET_LABELS))
        self.bat_labels = read_labels(path(BAT_LABELS))
        self.bat_species = np.array([is_species_label(label) for label in self.bat_labels])

        self.birdnet = Interpreter(model_path=path(BIRDNET_MODEL), num_threads=threads)
        self.embedder = Interpreter(model_content=embedding_model(path(BIRDNET_MODEL)), num_threads=threads)
        self.bat_classifier = Interpreter(model_path=path(BAT_CLASSIFIER), num_threads=threads)
        self.mdata = Interpreter(model_path=path(BIRDNET_MDATA_MODEL), num_threads=threads)
        for interpreter in (self.birdnet, self.embedder, self.bat_classifier, self.mdata):
            interpreter.allocate_tensors()
        self._week_filters = {}

    @staticmethod
    def _run(interpreter, batch):
        input_details = interpreter.get_input_details()[0]
        if tuple(input_details["shape"]) != batch.shape:
            interpreter.resize_tensor_input(input_details["index"], batch.shape)
            interpreter.allocate_tensors()
        interpreter.set_tensor(input_details["index"], batch)
        interpreter.invoke()
        return interpreter.get_tensor(interpreter.get_output_details()[0]["index"])

    def bird_scores(self, batch):
        return flat_sigmoid(self._run(self.birdnet, batch))

    def bat_scores(self, batch):
        embeddings = self._run(self.embedder, batch)
        return flat_sigmoid(self._run(self.bat_classifier, embeddings.astype("float32")))

    def bird_species_filter(self, week):
        if week not in self._week_filters:
            sample = np.array([[STUDY_LATITUDE, STUDY_LONGITUDE, week]], dtype="float32")
            occurrence = self._run(self.mdata, sample)[0]
            self._week_filters[week] = occurrence >= BIRD_LOCATION_FILTER_THRESHOLD
        return self._week_filters[week]


def embedding_model(model_path):
    with open(model_path, "rb") as f:
        model = flatbuffer_utils.read_model_from_bytearray(f.read())
    subgraph = model.subgraphs[0]
    embedding = subgraph.outputs[0] - 1
    assert b"GLOBAL_AVG_POOL" in subgraph.tensors[embedding].name, "unexpected BirdNET model layout"
    subgraph.outputs = [embedding]
    return bytes(flatbuffer_utils.convert_object_to_bytearray(model))


def birdnet_week(date):
    return (date.month - 1) * 4 + min(3, (date.day - 1) // 7) + 1

def read_wav_comment(path):
    with open(path, "rb") as f:
        header = f.read(4096)
    start = header.find(b"ICMT")
    if start < 0:
        return ""
    length = int.from_bytes(header[start + 4:start + 8], "little")
    return header[start + 8:start + 8 + length].split(b"\x00")[0].decode("ascii", errors="replace")


def recording_start(path, comment):
    match = COMMENT_TIME_PATTERN.search(comment)
    if match:
        hh, mm, ss, day, month, year, offset_hours, offset_minutes = match.groups()
        local = datetime.datetime(int(year), int(month), int(day), int(hh), int(mm), int(ss))
        offset_hours = int(offset_hours or 0)
        offset = datetime.timedelta(hours=offset_hours, minutes=int(offset_minutes or 0) * (1 if offset_hours >= 0 else -1))
        return local - offset
    match = FILENAME_TIME_PATTERN.search(os.path.basename(path))
    if match:
        return datetime.datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S")
    return None


def find_recordings(folder):
    recordings = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if name.lower().endswith(".wav") and not name.startswith("."):
                path = os.path.join(root, name)
                try:
                    comment = read_wav_comment(path)
                    start = recording_start(path, comment)
                except Exception:
                    traceback.print_exc()
                    continue
                if start is not None:
                    recordings.append((start, path, comment))
    recordings.sort()
    return recordings


def noise_padding(chunk, length, rng):
    try:
        noise = rng.normal(min(chunk) * 0.5, max(chunk) * 0.5, length)
    except ValueError:
        noise = np.zeros(length)
    return np.hstack((chunk, noise.astype("float32")))


class Chunker:
    def __init__(self, rate):
        self.rate = rate
        self.buffer = np.zeros(0, dtype="float32")
        self.position = 0
        self.rng = np.random.RandomState(42)

    def add(self, samples, final=False):
        self.buffer = np.concatenate((self.buffer, samples))
        while len(self.buffer) >= CHUNK_SAMPLES:
            yield self.position / self.rate, self.buffer[:CHUNK_SAMPLES]
            self.buffer = self.buffer[CHUNK_SAMPLES:]
            self.position += CHUNK_SAMPLES
        if final and len(self.buffer) >= CHUNK_SAMPLES // 3:
            yield self.position / self.rate, noise_padding(self.buffer, CHUNK_SAMPLES - len(self.buffer), self.rng)


SCORE_SCALE = 10000
EPOCH = datetime.datetime(1970, 1, 1)
SCORE_TEXT = np.array([f"{i / SCORE_SCALE:.4f}".rstrip("0").rstrip(".") for i in range(SCORE_SCALE + 1)])


class SkipError(Exception):
    pass


class Results:
    def __init__(self, parts_dir):
        self.parts_dir = parts_dir
        self.period = 0
        self.labels = {}
        self.counts = {}
        self.parts = defaultdict(list)
        self.pending = defaultdict(list)

    def add(self, folder, labels, times, scores, detected):
        self.labels[folder] = labels
        quantized = np.rint(scores * SCORE_SCALE).astype("uint16")
        for row, time in enumerate(times):
            self.pending[(self.period, folder, time.date(), time.hour)].append((time, quantized[row], detected[row]))

    def flush(self):
        written = []
        for key, rows in self.pending.items():
            counts = np.sum([d for _, _, d in rows], axis=0).astype("int64")
            part = os.path.join(self.parts_dir, uuid.uuid4().hex + ".npz")
            with open(part, "wb") as f:
                np.savez(f, times=np.array([(t - EPOCH).total_seconds() for t, _, _ in rows]), scores=np.stack([r for _, r, _ in rows]), counts=counts)
                f.flush()
                os.fsync(f.fileno())
            self.restore(key, part, counts)
            written.append([key[0], key[1], key[2].isoformat(), key[3], os.path.basename(part)])
        self.pending.clear()
        return written

    def restore(self, key, part, counts):
        if key not in self.counts:
            self.counts[key] = np.zeros(len(self.labels[key[1]]), dtype="int64")
        self.counts[key] += counts
        self.parts[key].append(part)

    def drop(self, folder):
        self.pending.clear()
        for key in [key for key in self.counts if key[1] == folder]:
            del self.counts[key]
            self.parts.pop(key, None)

    def hour(self, key):
        loaded = [np.load(part) for part in self.parts[key]]
        times = np.concatenate([p["times"] for p in loaded])
        scores = np.concatenate([p["scores"] for p in loaded])
        order = np.argsort(times, kind="stable")
        return times[order], scores[order]


class Control:
    def __init__(self, enabled):
        self.running = threading.Event()
        self.running.set()
        self.lock = threading.Lock()
        self.runner = None
        if enabled:
            threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        for line in sys.stdin:
            command = line.strip()
            if command == "pause":
                self.running.clear()
            elif command == "resume":
                self.running.set()
            else:
                continue
            self._tell_runner(command)
        os._exit(1)

    def _tell_runner(self, command):
        with self.lock:
            if self.runner is None:
                return
            try:
                self.runner.write(command + "\n")
                self.runner.flush()
            except (OSError, ValueError):
                pass

    def set_runner(self, stdin):
        with self.lock:
            self.runner = stdin
        if stdin is not None and not self.running.is_set():
            self._tell_runner("pause")

    def gate(self):
        if self.running.is_set():
            return
        emit(type="paused")
        self.running.wait()
        emit(type="resumed")


class Journal:
    def __init__(self, folder):
        self.folder = folder
        self.parts_dir = os.path.join(folder, "parts")
        os.makedirs(self.parts_dir, exist_ok=True)
        self.path = os.path.join(folder, "journal.jsonl")
        self.entries = []
        text = ""
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            for line in text.splitlines():
                try:
                    self.entries.append(json.loads(line))
                except ValueError:
                    pass
        self.file = open(self.path, "a", encoding="utf-8")
        if text and not text.endswith("\n"):
            self.file.write("\n")

    def add(self, **entry):
        self.file.write(json.dumps(entry) + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())
        self.entries.append(entry)

    def load_parts(self, parts):
        loaded = []
        try:
            for period, folder, day, hour, name in parts:
                path = os.path.join(self.parts_dir, name)
                with np.load(path) as data:
                    counts = data["counts"].astype("int64")
                loaded.append(((period, folder, datetime.date.fromisoformat(day), hour), path, counts))
        except Exception:
            return None
        return loaded

    def close(self):
        self.file.close()


KEEP_UNFINISHED_RUNS = 2
UNFINISHED_RUN_DAYS = 14


def run_folder(work_root, fingerprint):
    os.makedirs(work_root, exist_ok=True)
    name = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:20]
    others = []
    for other in os.listdir(work_root):
        path = os.path.join(work_root, other)
        if other == name or not os.path.isdir(path):
            continue
        journal = os.path.join(path, "journal.jsonl")
        others.append((os.path.getmtime(journal if os.path.exists(journal) else path), path))
    for index, (changed, path) in enumerate(sorted(others, reverse=True)):
        if index >= KEEP_UNFINISHED_RUNS or time.time() - changed > UNFINISHED_RUN_DAYS * 86400:
            shutil.rmtree(path, ignore_errors=True)
    return os.path.join(work_root, name)


def remove_own_folder(folder):
    if not os.path.isdir(folder):
        return
    for root, dirs, files in os.walk(folder):
        for name in dirs + files:
            try:
                os.chmod(os.path.join(root, name), 0o755 if name in dirs else 0o644)
            except OSError:
                pass
    try:
        os.chmod(folder, 0o755)
    except OSError:
        pass
    shutil.rmtree(folder, ignore_errors=True)


def move_into_place(staging, destination):
    for attempt in range(5):
        if os.path.exists(destination):
            raise FileExistsError(f"A results folder with this name already exists: {destination}")
        try:
            os.rename(staging, destination)
            return
        except OSError:
            time.sleep(1 + attempt)
    shutil.copytree(staging, destination)
    shutil.rmtree(staging, ignore_errors=True)


def score_batch(models, kind, batch, results, file_start, week):
    starts = [start for start, _ in batch]
    samples = np.stack([chunk for _, chunk in batch]).astype("float32")
    if kind == "bird":
        scores = models.bird_scores(samples)
        allowed = models.bird_species_filter(week)
        detected = (scores >= BIRD_MIN_CONFIDENCE) & allowed
        labels, folder = models.bird_labels, BIRD_MODEL_FOLDER
    else:
        scores = models.bat_scores(samples)
        detected = (scores >= BAT_MIN_CONFIDENCE) & models.bat_species
        labels, folder = models.bat_labels, BAT_MODEL_FOLDER
    times = [file_start + datetime.timedelta(seconds=start) for start in starts]
    results.add(folder, labels, times, scores, detected)


def analyze_file(models, path, file_start, results, on_progress):
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise SkipError()
        rate, frames = wav.getframerate(), wav.getnframes()
        analyze_bats = rate >= BAT_MIN_RECORDING_RATE
        week = birdnet_week(file_start)

        pipelines = [("bird", soxr.ResampleStream(rate, BIRD_RATE, 1, dtype="float32", quality="HQ"), Chunker(BIRD_RATE), [])]
        if analyze_bats:
            pipelines.append(("bat", soxr.ResampleStream(rate, BAT_RATE, 1, dtype="float32", quality="HQ"), Chunker(BAT_RATE), []))

        block = rate * READ_BLOCK_SECONDS
        read = 0
        while True:
            data = wav.readframes(block)
            final = len(data) == 0
            samples = np.frombuffer(data, dtype="<i2").astype("float32") / 32768.0
            read += len(samples)
            for kind, resampler, chunker, batch in pipelines:
                for chunk in chunker.add(resampler.resample_chunk(samples, last=final), final):
                    batch.append(chunk)
                    if len(batch) == BATCH_SIZE:
                        score_batch(models, kind, batch, results, file_start, week)
                        batch.clear()
                if final and batch:
                    score_batch(models, kind, batch, results, file_start, week)
                    batch.clear()
            on_progress(read / max(frames, 1))
            if final:
                return frames / rate, analyze_bats


class ZooModelError(Exception):
    pass


ZOO_ATTEMPTS = 4


def to_probabilities(scores, kind):
    if kind == "logits":
        return flat_sigmoid(scores)
    if kind == "softmax":
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)
    return np.clip(scores, 0, 1)


def zoo_label(label, birdnet_names):
    label = " ".join(str(label).replace(",", ";").split())
    return birdnet_names.get(label, label)


def run_zoo_model(zoo, spec, files, results, threads, birdnet_names, report, control, on_info, on_file):
    folder, threshold = spec["folder"], float(spec["threshold"])
    done = ok = 0
    loaded = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="crow-zoo-") as work:
        with open(os.path.join(work, "files.json"), "w", encoding="utf-8") as f:
            json.dump([path for _, path, _ in files], f)
        with open(os.path.join(work, "stderr.txt"), "w+", encoding="utf-8", errors="replace") as stderr:
            process = subprocess.Popen(
                [zoo["python"], zoo["runner"], "--model", spec["id"], "--files", os.path.join(work, "files.json"),
                 "--out", work, "--threads", str(threads)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            control.set_runner(process.stdin)
            labels, info = None, {}
            try:
                for line in process.stdout:
                    try:
                        message = json.loads(line)
                    except ValueError:
                        continue
                    if message["type"] == "status":
                        report(0, f"Loading {spec['name']} (the first time, this downloads the model)...")
                    elif message["type"] in ("paused", "resumed"):
                        emit(type=message["type"])
                    elif message["type"] == "model":
                        labels = [zoo_label(label, birdnet_names) for label in message["classes"]]
                        loaded = time.perf_counter()
                        info = {"clip_duration_s": message["clip_s"], "versions": message.get("versions", {})}
                        on_info(labels, info)
                    elif message["type"] == "segments":
                        info.update(clip_duration_s=message["clip_s"], segment_interval_s=message["interval_s"])
                        on_info(None, info)
                    elif message["type"] == "device":
                        info["device"] = {"used": message["device"], "gpu": message.get("gpu")}
                        on_info(None, info)
                    elif message["type"] == "file":
                        file = files[message["index"]]
                        try:
                            start, _, results.period = file
                            with np.load(message["npz"]) as data:
                                starts, scores = data["starts"], data["scores"].astype("float64")
                            scores = np.nan_to_num(scores, nan=0.0)
                            scores = to_probabilities(scores, spec["scores"])
                            times = [start + datetime.timedelta(seconds=float(offset)) for offset in starts]
                            results.add(folder, labels, times, scores, scores >= threshold)
                            error = None
                        except Exception as e:
                            traceback.print_exc()
                            results.pending.clear()
                            error = f"{type(e).__name__}: {e}"
                        if error:
                            on_file(file, None, error)
                        else:
                            on_file(file, results.flush(), None)
                            ok += 1
                        try:
                            os.remove(message["npz"])
                        except OSError:
                            pass
                        done += 1
                        report(done / len(files), None)
                    elif message["type"] == "file_error":
                        on_file(files[message["index"]], None, message.get("error"))
                        done += 1
                        report(done / len(files), None)
            finally:
                control.set_runner(None)
            process.wait()
            if labels is None:
                stderr.seek(0)
                lines = [line.strip() for line in stderr.read().splitlines() if line.strip()]
                raise ZooModelError(lines[-1] if lines else f"exit code {process.returncode}")
    return info, ok, time.perf_counter() - loaded


def segment_time(seconds):
    time = EPOCH + datetime.timedelta(seconds=seconds)
    fraction = f"{time.microsecond / 1e6:.4f}"[1:].rstrip("0").rstrip(".")
    return time.strftime("%Y-%m-%dT%H:%M:%S") + fraction + "Z"


def write_outputs(results, output, location, period):
    for key in sorted(k for k in results.counts if k[0] == period):
        _, folder, date, hour = key
        day = date.isoformat()
        directory = os.path.join(output, folder, day)
        os.makedirs(directory, exist_ok=True)
        times, scores = results.hour(key)
        counts = results.counts[key]
        stem = os.path.join(directory, f"{location}_{day}_{hour:02d}")
        labels = results.labels[folder]
        detected = sorted(np.nonzero(counts)[0], key=lambda i: (-counts[i], labels[i]))
        if detected:
            with open(stem + ".csv", "w", encoding="utf-8", newline="") as f:
                f.write("species,count\n")
                for index in detected:
                    f.write(f"{labels[index]},{counts[index]}\n")
        with open(stem + "_scores.csv", "w", encoding="utf-8", newline="") as f:
            f.write("time," + ",".join(labels) + "\n")
            for time, row in zip(times, SCORE_TEXT[scores]):
                f.write(segment_time(time) + "," + ",".join(row) + "\n")


def utc(time):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ") if time else None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def parse_comment(comment):
    device, gain = DEVICE_PATTERN.search(comment), GAIN_PATTERN.search(comment)
    battery, temperature = BATTERY_PATTERN.search(comment), TEMPERATURE_PATTERN.search(comment)
    return {
        "device_id": device and device.group(1),
        "gain": gain and gain.group(1),
        "battery_v": battery and float(battery.group(2)),
        "battery_bound": battery and (battery.group(1) or "").strip().replace(" than", "") or None,
        "temperature_c": temperature and float(temperature.group(1)),
        "stop_reason": token(stop.group(1)) if (stop := STOP_PATTERN.search(comment)) else None,
    }


def token(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def config_value(value):
    if value in ("", "-"):
        return None
    if value in ("Yes", "No"):
        return value == "Yes"
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if match := re.fullmatch(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d) \(UTC\)", value):
        return f"{match.group(1)}T{match.group(2)}Z"
    if match := re.fullmatch(r"(\d\d:\d\d) - (\d\d:\d\d) \(UTC\)", value):
        return {"start_utc": match.group(1), "end_utc": match.group(2)}
    if match := re.fullmatch(r"(\S+) \((\d+(?:\.\d+)*)\)", value):
        return {"name": match.group(1), "version": match.group(2)}
    if re.fullmatch(r"[A-Za-z][A-Za-z -]*", value):
        return token(value)
    return value


def read_card_files(folder):
    config, other_files = None, []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in sorted(files):
            path = os.path.join(root, name)
            if name.startswith(".") or name.lower().endswith(".wav"):
                continue
            if name.upper() == "CONFIG.TXT" and config is None:
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
                config = {"file": os.path.relpath(path, folder)}
                for line in text.splitlines():
                    key, colon, value = line.partition(":")
                    if colon and key.strip():
                        key, value = token(key), value.strip()
                        config[key] = (value if value != "-" else None) if key.endswith("_id") else config_value(value)
            else:
                other_files.append({"file": os.path.relpath(path, folder), "size_bytes": os.path.getsize(path)})
    return config, other_files


def write_meta(path, args, context, place, part, folder_name, recordings, first_day, last_day, photos, threads, extra_models):
    analyzed = [r for r in recordings if r["status"] == "analyzed"]
    model_file = lambda name: {"file": name, "sha256": sha256(os.path.join(args.models, name))}
    config, other_files = read_card_files(args.input)
    location, device = place.get("location") or {}, place.get("device") or {}
    meta = {
        "format_version": 1,
        "folder": folder_name,
        "created_utc": utc(datetime.datetime.now(datetime.timezone.utc)),
        "app": {
            **(context.get("app") or {}),
            "engine": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "soxr": package_version("soxr"),
                "ai_edge_litert": package_version("ai-edge-litert"),
                "threads": threads,
            },
        },
        "user": context.get("user"),
        "notes": context.get("notes"),
        "location": {"slug": place["location_slug"], "portal_id": location.get("id"), "name": location.get("name"),
                     "lat": location.get("lat"), "lon": location.get("lon")},
        "device": {"slug": place["device_slug"], "portal_id": device.get("id"), "name": device.get("name"),
                   "lat": device.get("lat"), "lon": device.get("lon"),
                   "checked_out_at": device.get("checked_out_at"),
                   "assigned_location_id": device.get("location_id"), "assigned_location_name": device.get("location_name"),
                   "audiomoth_ids": sorted({r["device_id"] for r in recordings if r["device_id"]})},
        "deployment": {
            "start_date": first_day.isoformat(),
            "end_date": last_day.isoformat(),
            "first_recording_start_utc": min((r["start_utc"] for r in analyzed), default=None),
            "last_recording_end_utc": max((r["end_utc"] for r in analyzed), default=None),
            "time_zone": "UTC",
            **({"part": part} if part else {}),
        },
        "recordings": {
            "found": len(recordings),
            "analyzed": len(analyzed),
            "skipped": sum(r["status"] == "skipped" for r in recordings),
            "skipped_bats": sum(r["status"] == "analyzed" and not r["bats_analyzed"] for r in recordings),
            "total_duration_s": round(sum(r["duration_s"] for r in analyzed), 3),
            "files": recordings,
        },
        "sd_card": {"name": context.get("sd_card_name"), "config": config, "other_files": other_files},
        "photos": photos,
        "models": {
            BIRD_MODEL_FOLDER: {
                "name": "BirdNET",
                "version": "2.4",
                "model": model_file(BIRDNET_MODEL),
                "labels": model_file(BIRDNET_LABELS),
                "sample_rate_hz": BIRD_RATE,
                "chunk_samples": CHUNK_SAMPLES,
                "chunk_duration_s": CHUNK_SAMPLES / BIRD_RATE,
                "chunk_overlap_s": 0,
                "min_final_chunk_fraction": 1 / 3,
                "final_chunk_padding": "gaussian_noise",
                "padding_seed": 42,
                "score_function": "sigmoid",
                "sigmoid_sensitivity": 1,
                "logit_clip": 15,
                "min_confidence": BIRD_MIN_CONFIDENCE,
                "location_filter": {
                    "model": model_file(BIRDNET_MDATA_MODEL),
                    "lat": STUDY_LATITUDE,
                    "lon": STUDY_LONGITUDE,
                    "threshold": BIRD_LOCATION_FILTER_THRESHOLD,
                    "weeks_per_year": 48,
                    "week_from": "recording_start_utc",
                },
                "resampler": "soxr",
                "resampler_quality": "HQ",
                "device": {"used": "cpu", "gpu": None},
            },
            BAT_MODEL_FOLDER: {
                "name": "BattyBirdNET",
                "version": "1.0",
                "model": model_file(BAT_CLASSIFIER),
                "labels": model_file(BAT_LABELS),
                "embedding_model": {**model_file(BIRDNET_MODEL), "layer": "GLOBAL_AVG_POOL", "size": 1024},
                "sample_rate_hz": BAT_RATE,
                "chunk_samples": CHUNK_SAMPLES,
                "chunk_duration_s": CHUNK_SAMPLES / BAT_RATE,
                "chunk_overlap_s": 0,
                "min_final_chunk_fraction": 1 / 3,
                "final_chunk_padding": "gaussian_noise",
                "padding_seed": 42,
                "score_function": "sigmoid",
                "sigmoid_sensitivity": 1,
                "logit_clip": 15,
                "min_confidence": BAT_MIN_CONFIDENCE,
                "min_recording_sample_rate_hz": BAT_MIN_RECORDING_RATE,
                "labels_kept": "species",
                "resampler": "soxr",
                "resampler_quality": "HQ",
                "device": {"used": "cpu", "gpu": None},
            },
            **extra_models,
        },
        "outputs": {
            "path": "<model>/<YYYY-MM-DD>/<location>_<YYYY-MM-DD>_<HH>",
            "time_zone": "UTC",
            "summary": {
                "file": "<location>_<YYYY-MM-DD>_<HH>.csv",
                "columns": ["species", "count"],
                "count_unit": "segments",
                "min_count": 1,
                "sort": ["count_desc", "species_asc"],
                "empty_hours": False,
            },
            "scores": {
                "file": "<location>_<YYYY-MM-DD>_<HH>_scores.csv",
                "columns": ["time", "<labels>"],
                "time": "segment_start_utc",
                "score_decimals": 4,
                "empty_hours": True,
            },
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")


def parse_utc(text):
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)

def photo_window(first_start):
    local_day = first_start.replace(tzinfo=datetime.timezone.utc).astimezone().date()
    start = datetime.datetime.combine(local_day, datetime.time()).astimezone()
    return start.astimezone(datetime.timezone.utc), datetime.datetime.now(datetime.timezone.utc)


def check_location_photo(photo, window):
    if not photo.get("taken_utc"):
        return None
    taken = parse_utc(photo["taken_utc"])
    if not window[0] <= taken <= window[1]:
        when = taken.astimezone().strftime("%Y-%m-%d %H:%M")
        start = window[0].astimezone().strftime("%Y-%m-%d")
        return f"The location photo was taken {when}, but it must be taken on or after {start}. Please select another photo."
    return None


def copy_photos(photos, folder, window):
    records = {}
    for kind, name in PHOTO_FILES.items():
        photo = photos.get(kind)
        if not photo:
            records[kind] = None
            continue
        file = name + os.path.splitext(photo["path"])[1].lower()
        shutil.copyfile(photo["path"], os.path.join(folder, file))
        records[kind] = {
            "file": file,
            "original_name": photo["name"],
            "sha256": sha256(photo["path"]),
            "taken_utc": photo.get("taken_utc"),
            "time_source": photo.get("time_source"),
            "lat": photo.get("lat"),
            "lon": photo.get("lon"),
        }
        if kind == "location":
            records[kind].update(distance_m=photo.get("distance_m"), max_distance_m=PHOTO_MAX_DISTANCE_M,
                                 valid_from_utc=utc(window[0]), valid_to_utc=utc(window[1]))
    return records


def make_read_only(folder):
    for root, dirs, files in os.walk(folder, topdown=False):
        for name in files:
            os.chmod(os.path.join(root, name), 0o444)
        os.chmod(root, 0o555)


def unreadable_reason(path, error):
    try:
        if os.path.getsize(path) == 0:
            return "empty_file"
    except OSError:
        return "unreadable"
    return "not_16bit_mono" if isinstance(error, SkipError) else "unreadable"


BENCHMARK_SECONDS = 20


def benchmark(models_dir, threads):
    """Times BirdNET + BattyBirdNET on generated 192 kHz audio, so the app can scale its time estimates to this computer."""
    threads = threads if threads > 0 else auto_threads()
    models = Models(models_dir, threads)
    rate = 192000
    noise = np.random.default_rng(0).normal(0, 0.05, rate * BENCHMARK_SECONDS)
    with tempfile.TemporaryDirectory(prefix="crow-benchmark-") as work:
        path = os.path.join(work, "benchmark.wav")
        with wave.open(path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes((np.clip(noise, -1, 1) * 32767).astype("<i2").tobytes())
        start = datetime.datetime(2026, 6, 1)
        analyze_file(models, path, start, Results(work), lambda fraction: None)
        times = []
        for _ in range(2):
            began = time.perf_counter()
            analyze_file(models, path, start, Results(work), lambda fraction: None)
            times.append(time.perf_counter() - began)
        emit(type="benchmark", audio_s=BENCHMARK_SECONDS, bat_audio_s=BENCHMARK_SECONDS, compute_s=min(times), threads=threads)


def main():
    if "--benchmark" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--benchmark", action="store_true")
        parser.add_argument("--models", required=True)
        parser.add_argument("--threads", type=int, default=0)
        args = parser.parse_args()
        return benchmark(args.models, args.threads)

    parser = argparse.ArgumentParser()
    for name in ("input", "output", "plan", "models"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--context", default="{}")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--zoo", default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--work-root", default=None)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    control = Control(args.control)
    context = json.loads(args.context)
    plan = json.loads(args.plan)

    for place in plan:
        for label, value in (("Location", place["location_slug"]), ("Device", place["device_slug"])):
            if not SLUG_PATTERN.match(value):
                return emit(type="error", message=f"{label} can only contain letters, numbers and hyphens.")
    starts = [parse_utc(place["from_utc"]).replace(tzinfo=None) if place.get("from_utc") else None for place in plan]
    if any(start is None for start in starts[1:]) or any(a >= b for a, b in zip(starts[1:], starts[2:])):
        return emit(type="error", message="Each location's first recording must be later than the location before it.")

    def period_of(start):
        return max(i for i, begin in enumerate(starts) if begin is None or start >= begin)

    recordings = find_recordings(args.input)
    if not recordings:
        return emit(type="error", message="No AudioMoth recordings (.WAV files) were found in that folder.")

    readable, records, periods, stamps = [], {}, {}, []
    for start, path, comment in recordings:
        periods[path] = period_of(start)
        try:
            details = parse_comment(comment)
        except Exception:
            traceback.print_exc()
            details = parse_comment("")
        record = records[path] = {
            "file": os.path.relpath(path, args.input),
            "size_bytes": None,
            "start_utc": utc(start),
            "end_utc": None,
            "duration_s": None,
            "sample_rate_hz": None,
            "status": "skipped",
            "skip_reason": None,
            "bats_analyzed": False,
            **details,
        }
        try:
            stat = os.stat(path)
            record["size_bytes"] = stat.st_size
            stamps.append([record["file"], stat.st_size, stat.st_mtime_ns])
            with wave.open(path, "rb") as wav:
                if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                    raise SkipError()
                rate = wav.getframerate()
                duration = wav.getnframes() / rate
            record.update(duration_s=round(duration, 3), sample_rate_hz=rate, end_utc=utc(start + datetime.timedelta(seconds=duration)))
            readable.append((start, path, duration))
        except (wave.Error, SkipError, ValueError, EOFError, OSError) as e:
            record["skip_reason"] = unreadable_reason(path, e)
        except Exception:
            traceback.print_exc()
            record["skip_reason"] = "unreadable"

    if not readable:
        return emit(type="error", message="None of the recordings could be read.")

    fingerprint = {"format": 1, "app": (context.get("app") or {}).get("version"),
                   "offline": args.offline, "recordings": stamps,
                   "places": [[p["location_slug"], p["device_slug"], p.get("from_utc")] for p in plan]}
    work = run_folder(args.work_root, fingerprint) if args.work_root else tempfile.mkdtemp(prefix="crow-")
    journal = Journal(work)
    emit(type="run", folder=work)
    written = {entry["written"] for entry in journal.entries if "written" in entry}

    for entry in journal.entries:
        if "writing" in entry and entry["writing"] not in written and entry.get("path"):
            remove_own_folder(entry["path"])

    parts_info = []
    for index, place in enumerate(plan):
        mine = [(start, path, duration) for start, path, duration in readable if periods[path] == index]
        if not mine:
            name = f"{place['location'].get('name')} / {place['device'].get('name')}"
            return emit(type="error", message=f"No readable recordings fall in the time for {name}.")
        first_day = min(start for start, _, _ in mine).date()
        last_day = max(start + datetime.timedelta(seconds=max(duration - 1, 0)) for start, _, duration in mine).date()
        folder_name = f"{place['location_slug']}_{place['device_slug']}_{first_day.isoformat()}_{last_day.isoformat()}"
        if args.offline:
            folder_name = f"NotForUpload_{first_day.isoformat()}_{last_day.isoformat()}"
        destination = os.path.join(args.output, folder_name)
        if os.path.exists(destination) and folder_name not in written:
            return emit(type="error", message=f"A results folder with this name already exists: {destination}. Move or rename it, then try again.")
        if any(info["folder_name"] == folder_name for info in parts_info):
            return emit(type="error", message=f"Two locations would make the same results folder ({folder_name}). Use a different location, AudioMoth, or time.")
        window = photo_window(min(start for start, _, _ in mine))
        location_photo = (place.get("photos") or {}).get("location")
        if location_photo:
            problem = check_location_photo(location_photo, window)
            if problem:
                return emit(type="error", message=(f"Location {index + 1}: " if len(plan) > 1 else "") + problem)
        parts_info.append({"first_day": first_day, "last_day": last_day, "window": window,
                           "folder_name": folder_name, "destination": destination})

    emit(type="progress", fraction=0, message="Loading models...")
    threads = args.threads if args.threads > 0 else auto_threads()
    models = Models(args.models, threads)

    results = Results(journal.parts_dir)
    results.labels[BIRD_MODEL_FOLDER] = models.bird_labels
    results.labels[BAT_MODEL_FOLDER] = models.bat_labels

    def restore(entry):
        loaded = journal.load_parts(entry.get("parts") or [])
        if loaded is None:
            return False
        for key, part, counts in loaded:
            results.restore(key, part, counts)
        return True

    earlier = {entry["recording"]: entry for entry in journal.entries if entry.get("stage") == "builtin"}
    continuing = sum(records[path]["file"] in earlier for _, path, _ in readable)
    if continuing:
        emit(type="progress", fraction=continuing / len(readable),
             message=f"Continuing where detection stopped: {continuing} of {len(readable)} recordings were already done.")

    analyzed = 0
    new_audio_s = new_bat_audio_s = 0.0
    errors = []
    began = time.perf_counter()
    for index, (start, path, duration) in enumerate(readable):
        record = records[path]
        entry = earlier.get(record["file"])
        if entry and restore(entry):
            if entry["status"] == "analyzed":
                analyzed += 1
                record.update(status="analyzed", bats_analyzed=entry["bats_analyzed"])
            else:
                record["skip_reason"] = entry["skip_reason"]
            continue
        message = f"Detecting species in recording {index + 1} of {len(readable)}..."

        def report(fraction, index=index, message=message):
            control.gate()
            emit(type="progress", fraction=(index + fraction) / len(readable), message=message)

        report(0)
        results.period = periods[path]
        failure = None
        for attempt in range(2):
            try:
                _, bats_analyzed = analyze_file(models, path, start, results, report)
                failure = None
                break
            except (wave.Error, SkipError, ValueError, EOFError, OSError) as e:
                results.pending.clear()
                failure = e
                break
            except Exception as e:
                traceback.print_exc()
                results.pending.clear()
                failure = e
        if isinstance(failure, (wave.Error, SkipError, ValueError, EOFError, OSError)):
            record["skip_reason"] = unreadable_reason(path, failure)
            if not isinstance(failure, OSError):
                journal.add(stage="builtin", recording=record["file"], status="skipped", skip_reason=record["skip_reason"])
            continue
        if failure is not None:
            record["skip_reason"] = "unreadable"
            errors.append(f"{record['file']}: {type(failure).__name__}: {failure}")
            continue

        parts = results.flush()
        journal.add(stage="builtin", recording=record["file"], status="analyzed", bats_analyzed=bats_analyzed, parts=parts)
        analyzed += 1
        new_audio_s += duration
        new_bat_audio_s += duration if bats_analyzed else 0
        record.update(status="analyzed", bats_analyzed=bats_analyzed)

    if analyzed == 0:
        if errors:
            return emit(type="error", message=f"Detection failed on every recording. The first error was {errors[0]}")
        return emit(type="error", message="None of the recordings could be read.")

    timings = []
    if new_audio_s:
        timings.append({"model": "builtin", "audio_s": new_audio_s, "bat_audio_s": new_bat_audio_s, "compute_s": time.perf_counter() - began})

    zoo = json.loads(args.zoo) if args.zoo else {"models": []}
    extra_models = {}
    files = [(start, path, periods[path]) for start, path, _ in readable if records[path]["status"] == "analyzed"]
    durations = {path: duration for _, path, duration in readable}
    birdnet_names = {label.split("_")[0]: label for label in models.bird_labels}
    for number, spec in enumerate(zoo["models"], 1):
        def report(fraction, message, number=number, spec=spec):
            emit(type="progress", fraction=fraction, message=message or f"Running {spec['name']} ({number} of {len(zoo['models'])} extra models)...")
        folder = spec["folder"]
        stage = f"{folder}@{spec['threshold']}@{zoo.get('zoo_version')}"
        entries = [entry for entry in journal.entries if entry.get("stage") == stage]
        record = {"name": spec["name"], "source": "bioacoustics-model-zoo", "zoo_model": spec["id"], "zoo_version": zoo.get("zoo_version"),
                  "score_function": {"logits": "sigmoid", "softmax": "softmax"}.get(spec["scores"], "model_output"),
                  "min_confidence": float(spec["threshold"])}
        finished = next((entry["record"] for entry in entries if "record" in entry), None)
        if finished and finished["status"] == "failed":
            extra_models[folder] = finished
            continue

        info, failed, ok, done = {}, [], 0, set()
        for entry in entries:
            if "labels" in entry:
                results.labels[folder] = entry["labels"]
            if "info" in entry:
                info = entry["info"]
        for entry in entries:
            if "recording" not in entry or folder not in results.labels:
                continue
            if entry.get("error"):
                failed.append(os.path.basename(entry["recording"]))
            elif not restore(entry):
                continue
            else:
                ok += 1
            done.add(entry["recording"])
        remaining = [file for file in files if records[file[1]]["file"] not in done]

        def on_info(labels, new_info, stage=stage):
            journal.add(stage=stage, **({"labels": labels} if labels else {}), info=new_info)

        def on_file(file, parts, error, stage=stage):
            name = records[file[1]]["file"]
            done.add(name)
            if error:
                failed.append(os.path.basename(name))
                journal.add(stage=stage, recording=name, error=error)
            else:
                journal.add(stage=stage, recording=name, parts=parts)

        report(len(done) / len(files), None)
        try:
            timed = remaining == files
            for attempt in range(ZOO_ATTEMPTS):
                if not remaining:
                    break
                before = len(remaining)
                info, new_ok, compute_s = run_zoo_model(zoo, spec, remaining, results, threads, birdnet_names, report, control, on_info, on_file)
                ok += new_ok
                remaining = [file for file in remaining if records[file[1]]["file"] not in done]
                if timed and attempt == 0 and not remaining and new_ok:
                    timings.append({"model": spec["id"], "audio_s": sum(durations[path] for _, path, _ in files), "compute_s": compute_s})
                if remaining and len(remaining) == before and attempt > 0:
                    on_file(remaining.pop(0), None, "the model stopped while analyzing this recording")
            for _, path, _ in remaining:
                on_file((None, path, None), None, "the model stopped before analyzing this recording")
            if ok == 0:
                raise ZooModelError("the model could not analyze any of the recordings")
            record.update(status="completed", **info, files_failed=failed)
        except Exception as e:
            if not isinstance(e, (ZooModelError, OSError)):
                traceback.print_exc()
            results.drop(folder)
            record.update(status="failed", error=str(e))
        journal.add(stage=stage, record=record)
        extra_models[folder] = record

    emit(type="progress", fraction=1, message="Writing results...")
    try:
        for index, (place, info) in enumerate(zip(plan, parts_info)):
            if info["folder_name"] in written and os.path.exists(info["destination"]):
                continue
            staging = info["destination"] + ".partial"
            shutil.rmtree(staging, ignore_errors=True)
            os.makedirs(staging, exist_ok=True)
            write_outputs(results, staging, place["location_slug"], index)
            photo_records = copy_photos(place.get("photos") or {}, staging, info["window"])
            mine = [r for path, r in records.items() if periods[path] == index]
            names = {os.path.basename(r["file"]) for r in mine}
            part_models = {folder: {**m, **({"files_failed": [f for f in m["files_failed"] if f in names]} if "files_failed" in m else {})}
                           for folder, m in extra_models.items()}
            part = None
            if len(plan) > 1:
                part = {"number": index + 1, "of": len(plan), "from_utc": place.get("from_utc"),
                        "to_utc": plan[index + 1]["from_utc"] if index + 1 < len(plan) else None,
                        "folders": [p["folder_name"] for p in parts_info]}
            if not args.offline:
                write_meta(os.path.join(staging, "META.TXT"), args, context, place, part, info["folder_name"], mine,
                           info["first_day"], info["last_day"], photo_records, threads, part_models)
            journal.add(writing=info["folder_name"], path=os.path.abspath(info["destination"]))
            move_into_place(staging, info["destination"])
            journal.add(written=info["folder_name"])
            try:
                make_read_only(info["destination"])
            except OSError:
                traceback.print_exc()
    except OSError as e:
        traceback.print_exc()
        return emit(type="error", message=f"The results could not be saved in {args.output} ({e.strerror or e}). "
                                          "Check there is free space, or choose another save folder, then run detections again. "
                                          "Recordings that were already checked will not be checked again.")
    journal.close()
    shutil.rmtree(work, ignore_errors=True)

    emit(type="done", path=parts_info[0]["destination"], paths=[p["destination"] for p in parts_info], analyzed=analyzed, skipped=len(records) - analyzed,
         failed_models=[m["name"] for m in extra_models.values() if m["status"] == "failed"], timings=timings, threads=threads,
         errors=errors + [f"{m['name']}: {m['error']}" for m in extra_models.values() if m["status"] == "failed"] +
                [f"{m['name']} could not analyze {', '.join(m['files_failed'])}" for m in extra_models.values() if m.get("files_failed")],
         devices=[{"name": "BirdNET and BattyBirdNET", "device": "cpu", "gpu": None}] +
                 [{"name": m["name"], "device": m["device"]["used"], "gpu": m["device"]["gpu"]}
                  for m in extra_models.values() if m["status"] == "completed" and m.get("device")])


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        traceback.print_exc()
        emit(type="error", message=f"Detection stopped because of an unexpected error ({type(error).__name__}: {error}).")
        sys.exit(1)
