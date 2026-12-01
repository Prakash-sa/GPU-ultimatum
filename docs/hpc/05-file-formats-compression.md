# 5. File formats, compression and feature pipelines

How large datasets are laid out on disk, how they are compressed, and what feature
engineering asks of the infrastructure. Maps to the posting's "optimize data pipelines and
I/O patterns ... file formats, compression strategies, and feature engineering inputs" and
"familiarity with LZ4, zstd, time series compression, and columnar storage".

## Row vs columnar

| | Row-oriented | Columnar |
|---|---|---|
| Layout | all fields of record 1, then record 2, ... | all values of column A, then column B, ... |
| Examples | CSV, JSON lines, Avro, TFRecord, database pages | Parquet, ORC, Arrow, kdb+ splayed tables |
| Good for | appending one record, reading whole records, OLTP | scanning a few columns of many rows, analytics, ML features |
| Compression | mixed types side by side, poor | similar values side by side, excellent |

A query that reads 3 columns of a 200-column table reads ~1.5% of the bytes in a
columnar file, and those bytes compress well. That is the whole reason analytics and
feature pipelines use columnar formats.

## Parquet

The default on-disk columnar format.

```mermaid
flowchart TB
  F[Parquet file] --> RG1[Row group 1<br/>~128 MB–1 GB of rows]
  F --> RG2[Row group 2]
  F --> FT[Footer: schema, row-group and<br/>column-chunk offsets, statistics]
  RG1 --> CC1[Column chunk: price]
  RG1 --> CC2[Column chunk: symbol]
  CC1 --> P1[Page ~1 MB<br/>encoded + compressed]
  CC1 --> P2[Page]
  CC2 --> D[Dictionary page]
  CC2 --> P3[Data pages: dictionary indices<br/>RLE / bit-packed]
```

- **Row group**: a horizontal slice of rows. Unit of parallelism (one reader thread per row
  group) and of skipping.
- **Column chunk**: one column inside one row group, stored contiguously.
- **Page**: unit of encoding and compression inside a chunk (around 1 MB).
- **Footer**: schema plus, per column chunk, its offset and **statistics** (min, max,
  null count). A reader fetches the footer first, then only the chunks it needs.

Encodings, applied before compression:

- **Dictionary**: replace repeated values (symbols, exchange codes) by small integer ids.
  Falls back to plain encoding if the dictionary grows too large.
- **RLE / bit-packing**: runs of equal ids become (value, count); small ids packed into as
  few bits as needed.
- **Delta encodings** (`DELTA_BINARY_PACKED`) for sorted integers and timestamps;
  **BYTE_STREAM_SPLIT** for floats (byte shuffle, helps the compressor).

Two optimizations every reader relies on:

- **Projection**: read only the needed columns.
- **Predicate pushdown**: skip row groups (and pages, with page indexes) whose min/max
  cannot match the filter. Only works if data is **sorted or clustered** by the filter
  column. Unsorted timestamps give every row group the full min/max range and nothing is
  skipped.

```python
import pyarrow.dataset as ds
t = ds.dataset("s3://bucket/ticks/", format="parquet", partitioning="hive") \
      .to_table(columns=["ts", "price"],
                filter=(ds.field("date") == "2026-11-02") & (ds.field("symbol") == "AAPL"))
```

Sizing advice:

- Files of **256 MB–1 GB**; row groups **128 MB–1 GB** uncompressed. Thousands of 1 MB
  files bring back the small-file problem from [parallel storage](04-parallel-storage.md).
- Sort within a file by the most common filter column (time, then symbol, or the reverse).
- Use **zstd** (level 1–3) as the default codec; Snappy or LZ4 if CPU is the limit.
- Avoid too many partitions: `date=/symbol=` with 10,000 symbols per day makes 10,000 tiny
  files per day. Partition by date, sort by symbol inside.

### ORC

Similar to Parquet (stripes ≈ row groups, built-in indexes, bloom filters). Strong in the
Hive ecosystem; Parquet has the wider reader support.

## Arrow

Arrow is the **in-memory** columnar format; Parquet is the on-disk one.

- Fixed, language-independent layout: contiguous value buffers, validity bitmaps,
  offsets for strings. Python, C++, Rust, Java read the same bytes without converting.
- **Zero-copy**: pandas (with Arrow types), Polars, DuckDB, Ray, Spark can exchange
  tables without serializing.
- **Arrow IPC / Feather v2**: the in-memory layout written to a file (optionally LZ4 or
  zstd). Can be memory-mapped and read with almost no CPU. Good for intermediate caches
  and for sharing between processes in `/dev/shm`.
- **Arrow Flight**: RPC protocol that ships Arrow record batches over gRPC; fast data
  service transport.

Rule: Parquet for storage and exchange across systems (smaller, has stats); Arrow IPC for
hot local caches where decode cost matters more than size.

## Array formats

For dense N-dimensional numeric data (simulations, images, model inputs):

| Format | Notes |
|---|---|
| **HDF5** | one file with groups and chunked, compressed datasets. Parallel HDF5 over MPI-IO. Weak for concurrent writers and object storage. |
| **NetCDF-4** | climate/science conventions on top of HDF5. |
| **Zarr** | each chunk is a separate object/file; great on S3 and for parallel writers; choose chunk sizes ≥ 1–10 MB to avoid small-object overhead. |
| **NumPy `.npy` + memmap** | simplest; no compression; perfect for fixed-size records read by index. |

Chunk shape should match the access pattern: chunk along time if you read time slices.

## Training formats

Training loaders want large sequential reads and cheap random sampling.

| Format | How it works |
|---|---|
| **WebDataset** | tar shards of samples (`000123.jpg`, `000123.json`); stream shards, shuffle within a buffer. Works on any FS or HTTP/S3. |
| **TFRecord** | length-prefixed protobuf records in large files. |
| **Mosaic MDS** (StreamingDataset) | shards with an index for random access, built for streaming from object storage with deterministic resumption. |
| **Parquet / Arrow** | tabular features; read by row group. |
| **LMDB** | memory-mapped key-value store; fast random reads on a local copy. |

Shard size 100 MB–1 GB; number of shards ≫ number of data-loader workers so each worker
gets its own.

## Time-series and tick data

Trading research lives on time series: trades, quotes, order-book updates, bars.

### kdb+/q

The standard tick database in finance.

- **Columnar on disk.** A **splayed** table is a directory with one file per column.
- **Partitioned** tables split splayed tables by date (`/db/2026.11.02/trade/price`),
  and optionally by **segments** across several disks or filesystems (`par.txt`).
- Attribute `` `p# `` (parted) on `sym` means rows are grouped by symbol inside each
  date, so a symbol lookup is a contiguous read.
- Typical architecture: **tickerplant** (logs incoming ticks) → **RDB** (today in memory)
  → end-of-day write to **HDB** (historical, on disk). Queries over the HDB are memory-mapped
  column reads, so filesystem latency and page cache matter a lot.

### Other systems

- **ArcticDB**: Python-native dataframe database on object storage (S3) or LMDB; versioned
  symbols, columnar chunks, good for research dataframes.
- **Parquet + DuckDB/Polars** on a parallel FS or S3: common open stack.
- TimescaleDB, QuestDB, ClickHouse, InfluxDB: database engines with time partitioning.

### Layout rules for ticks

- Partition by **date** (the natural unit of ingest and retention). Within a date, sort
  by `(symbol, timestamp)` so per-symbol queries read a contiguous range.
- Store symbols as dictionary-encoded or enumerated ints.
- Timestamps as int64 nanoseconds; prices as scaled int64 (or float64) consistently.
- Keep raw (as received) and normalized (cleaned, corrected) separately; never edit raw.

## Compression codecs

Approximate single-core numbers for typical data; real ratios depend heavily on content.

| Codec | Compress | Decompress | Ratio | Use |
|---|---|---|---|---|
| **LZ4** | ~500–800 MB/s | ~3–5 GB/s | low (~2×) | hot data, when CPU is precious; Arrow IPC |
| **Snappy** | ~400–600 MB/s | ~1.5–2 GB/s | low | legacy Parquet default |
| **zstd -1 ... -3** | ~300–500 MB/s | ~1–1.5 GB/s | medium (~3×) | default for Parquet, archives, checkpoints |
| **zstd negative levels** (`--fast=N`) | faster than level 1, nears LZ4 | ~1.5 GB/s+ | lower | streaming at network speed |
| **zstd -19 / --ultra -22** | a few MB/s | ~1 GB/s | high | write-once, read-many archives |
| **gzip / deflate -6** | ~30–60 MB/s | ~300–400 MB/s | medium | compatibility only |
| **brotli** | slow at high levels | ~400 MB/s | high | web assets |
| **xz / lzma** | ~1–5 MB/s | ~50–150 MB/s | highest | cold archives where size is all |

zstd decompresses at about the same speed at every level; higher levels only cost
compression time. So "write once, read many" data can use high levels for free reads.

### When ratio wins and when speed wins

Effective read rate ≈ min(storage bandwidth × ratio, decompression speed × cores).

- Reading at 2 GB/s from a shared FS with zstd ratio 3 and 16 decode cores: you get ~6 GB/s
  of data. Compression **increases** throughput.
- Reading from local NVMe at 7 GB/s with gzip on 2 cores: ~0.7 GB/s. Compression
  **decreases** throughput. Use LZ4 or nothing.
- Over a WAN, CPU is cheap compared with bandwidth: compress hard.

### zstd dictionaries

Small records (a few KB: JSON messages, single ticks) compress badly alone because the
compressor has no history. Train a dictionary on samples and reuse it:

```bash
zstd --train samples/* -o ticks.dict
zstd -D ticks.dict msg.json
```

### Shuffle filters (Blosc)

For arrays of numbers, the bytes that change slowly (exponent, high bytes) are spread out.
**Byte shuffle** regroups byte 0 of every value, then byte 1, and so on, so compressors see
long runs. **Bit shuffle** does the same per bit. Blosc combines shuffle with LZ4/zstd and
multithreading; used in Zarr, HDF5 filters, PyTables. Parquet's `BYTE_STREAM_SPLIT` is the
same idea.

## Time-series compression

General codecs see bytes; time-series codecs use the structure.

| Technique | Idea | Good for |
|---|---|---|
| **Delta** | store `x[i] − x[i−1]` | monotone timestamps, sequence numbers |
| **Delta-of-delta** | store change of the delta; regular intervals give zeros | timestamps at fixed rate (Gorilla) |
| **ZigZag + varint** | map signed to unsigned (`(n<<1) ^ (n>>63)`), then 7 bits per byte | small signed deltas |
| **Frame of reference** | subtract block minimum, bit-pack the rest | values in a narrow range |
| **Gorilla XOR** | XOR each float with the previous; store only the meaningful bits | slowly changing floats (prices, gauges) |
| **Dictionary** | symbol/strings → ids | symbols, venues, flags |
| **Simple8b** | pack many small ints into one 64-bit word with a selector | outputs of delta coding |
| **Chimp, ALP** | newer float schemes; ALP turns decimal-like floats into ints | prices stored as floats |

Typical chain for ticks: timestamp → delta-of-delta → zigzag → varint/Simple8b;
price → scaled int → delta → zigzag → bit-pack (or Gorilla XOR on floats); symbol →
dictionary; then optionally zstd over the result.

### Try it

[src/ts_compress.py](src/ts_compress.py) builds a synthetic tick series, applies delta,
delta-of-delta, zigzag + varint and XOR float encoding, and compares the sizes against
zlib, lzma, and zstd/lz4 when installed:

```bash
python docs/hpc/src/ts_compress.py
```

## Feature engineering infrastructure

Feature pipelines turn raw data (ticks, fundamentals, alt data) into model inputs.

### Batch vs streaming

| | Batch | Streaming |
|---|---|---|
| Input | historical files (Parquet, kdb+ HDB) | live feed (Kafka, tickerplant) |
| Compute | Spark, Polars, DuckDB, Dask, Ray Data, q | Flink, Kafka Streams, q, custom C++ |
| Concern | throughput, cost, reproducibility | latency, exactly-once, state |

Research needs both to produce **the same numbers**: a feature computed in backtests must
match what is computed live. Sharing code between the two paths is the main design goal.

### Point-in-time correctness

The worst bug in a feature pipeline is **look-ahead leakage**: using information that was
not available at the decision time.

- Join with **as-of joins** (latest value with `ts ≤ event_ts`), never exact or forward joins.
  kdb+ `aj`, pandas `merge_asof`, Polars `join_asof`, DuckDB `ASOF JOIN`.
- Use **knowledge time** (when the data arrived), not only event time. Restated
  fundamentals and corrected ticks must keep their original versions.
- Keep data **bitemporal** (event time + knowledge time) or versioned (ArcticDB, Delta,
  Iceberg snapshots) so a backtest can see the data as it was.

### Feature stores

Store feature definitions and values once, serve them offline (training, backtests,
point-in-time joins) and online (low-latency lookup). Examples: Feast, Tecton, Hopsworks,
or in-house on Parquet + Redis. Main infrastructure needs: storage for wide historical
tables, a low-latency key-value store, and consistent backfills.

### Choosing an engine

| Engine | Strength | Watch out for |
|---|---|---|
| **Polars** | single node, multi-threaded, lazy, streaming mode | data larger than RAM needs streaming engine |
| **DuckDB** | SQL on Parquet/Arrow, out-of-core, as-of joins | one node |
| **pandas** | ubiquitous | single-threaded, 5–10× memory overhead |
| **Spark** | huge joins and shuffles across a cluster | JVM tuning, shuffle spill, small files |
| **Dask** | scales pandas/NumPy APIs on Slurm | scheduler overhead with many tiny tasks |
| **Ray Data** | streaming batches into GPU training, heterogeneous CPU/GPU stages | object store spill |
| **kdb+/q** | in-memory and on-disk tick analytics | licensing, specialist language |

Start with Polars or DuckDB on one large node; a 2 TB RAM node handles a lot. Move to a
cluster engine only when a single node clearly cannot.

### Where pipelines hurt the infrastructure

- **Wide joins and shuffles**: every partition sends data to every other; network and
  local disk spill. Pre-partition both sides by the join key (date, symbol).
- **Memory blowups**: pandas objects, string columns and intermediate copies exceed RAM;
  the OOM killer ends the job. Use Arrow types, lazy execution, streaming, explicit
  `dtype`s.
- **Small files**: each Spark task writes one file per partition; thousands of KB-sized
  Parquet files per day. Compact after writing.
- **Re-computation**: cache expensive intermediate stages as Parquet keyed by
  (code version, input version, parameters), so reruns skip them.
- **Hot spots**: many jobs reading the same few files saturate one OST; stripe wider or
  replicate popular data.

## Check yourself

1. Why does a query on a Parquet dataset filtered on `symbol` still read every row group?

    ??? note "Answer"
        Predicate pushdown uses per-row-group min/max stats. If rows are not sorted or
        clustered by symbol, every row group's range covers almost all symbols and nothing
        can be skipped. Sort by symbol inside each file (or partition by it, if partitions
        stay large enough).

2. Parquet vs Arrow IPC for a local cache read by 8 data-loader workers each epoch?

    ??? note "Answer"
        Arrow IPC (uncompressed or LZ4) in local NVMe or `/dev/shm`, memory-mapped: zero
        decode cost and shared pages between workers. Parquet is smaller but needs decoding
        and decompression every read.

3. When does compression make reads faster?

    ??? note "Answer"
        When storage or network bandwidth is the bottleneck and decompression throughput
        (per core × cores) exceeds storage bandwidth × ratio. Over a shared FS or WAN,
        zstd usually speeds things up; on local NVMe with a slow codec, it slows them down.

4. Why is zstd level 19 acceptable for archives that are read often?

    ??? note "Answer"
        zstd decompression speed is about the same at every level; only compression is
        slow. Write-once read-many data pays the cost once.

5. Explain delta-of-delta encoding and why it suits timestamps.

    ??? note "Answer"
        Store the difference between consecutive deltas. Regularly spaced timestamps have
        nearly constant deltas, so the second difference is mostly 0 or tiny, which takes
        a bit or two each after zigzag/variable-length packing.

6. What is Gorilla XOR encoding?

    ??? note "Answer"
        XOR each float64 with the previous value. Similar values share sign, exponent and
        high mantissa bits, so the XOR has many leading and trailing zeros. Store only
        the count of leading zeros, the length and the meaningful middle bits, or a single
        0 bit if the value repeats.

7. How do you prevent look-ahead leakage in a feature join?

    ??? note "Answer"
        Use as-of joins on knowledge time (when the data became available), keep
        bitemporal or versioned data so restated values don't overwrite history, and
        test with known-leak fixtures.

8. A Spark feature job writes 50,000 tiny Parquet files per day. What is wrong and how do you fix it?

    ??? note "Answer"
        Too many output partitions (one file per task per partition). Repartition or
        coalesce by the partition key before writing, set target file size, or run a
        compaction job. Small files hurt metadata servers and every later read.

9. Why are kdb+ HDB queries sensitive to the filesystem?

    ??? note "Answer"
        HDB tables are splayed column files memory-mapped on query. Each query touches
        many column files across date partitions; page-cache residency, file open latency
        and per-file metadata cost directly set query latency.
