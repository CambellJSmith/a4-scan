# A4 Scan

Turns a phone into a measuring 3D scanner. Put an object on a sheet of A4 paper, walk round it with your phone, and get a 3D model on your PC with real dimensions in millimetres, each with a stated ± uncertainty.

The sheet of paper sets the scale. Everything runs on your PC: no cloud service, no account, no app on the phone. Building a model from 40 photos took 5 to 11 minutes on a four-core laptop that was also doing other work.

## Start

You need [uv](https://docs.astral.sh/uv/). No graphics card is needed. It was built and tested on Linux; macOS and Windows should work but have not been tried.

```bash
uv run a4scan
```

This opens the PC page in your browser. Scan the QR code with your phone and open the link.

The first time, the phone warns that the connection is not private. That is expected: phones only allow camera use on encrypted pages, and your PC signs its own certificate. Choose *Advanced*, then *Continue* (on iPhone: *Show Details*, then *visit this website*).

Scans are saved in `A4 Scans` in your home folder. Use `--dir` to change that.

### If you use a VPN, or the phone is on another network

A VPN on the PC or phone often blocks the direct link. Choose **Remote link (VPN)** on the PC page. The PC then opens an encrypted tunnel through a public relay and shows a new QR code that works from anywhere, including mobile data. It tries these and picks the fastest:

| Relay | Needs |
|---|---|
| Cloudflare quick tunnel | the `cloudflared` program installed |
| srv.us | nothing extra (uses `ssh`) |
| localhost.run | nothing extra (uses `ssh`, slow) |

The relay can technically see the photos while they pass through. The link contains a long random key, and stops working when you close the program.

### If the phone cannot open the direct link

A firewall on the PC may be blocking it. The PC page says so when it can tell, and gives the command that opens the port. The remote link works without opening any port.

## How to get an accurate scan

1. **Use a flat sheet of plain A4.** Tape the corners down on a table that is darker than the paper. Wood grain or a pattern helps, and also gives the true ground level if the paper curls.
2. **Recommended: measure the sheet** with a ruler or caliper and enter it under *Paper size* after the scan. You can skip this, and the program then uses standard A4. Because A4 sheets can vary by 2 mm per side, sizes may then be off by ±0.55 %: ±0.27 mm on a 50 mm object, ±0.55 mm on a 100 mm one. The results page shows the figure for your object. Entering the true size of one part of the object works as well.
3. **Stand the object in the middle**, with paper visible all round. Never move the object or the sheet during the scan.
4. **Go round at three heights**: low, middle, and looking down. The phone takes a photo each time you hold still at a new angle. Aim to fill the whole dome.
5. **Give plain or shiny objects some texture.** The cameras need something to match. Scan spray, dry shampoo or bits of patterned tape work. For a plain object on a plain table, print the marker sheet from the PC page.

## How accurate is it?

The figures below come from 12 simulated scans, where the true size is known exactly. The photos are drawn with lens distortion, blur, noise, refocusing and JPEG compression, and go through the same program as real ones. **It has not yet been checked with a real phone and a real object.** Before you rely on it, scan something you can measure with a caliper.

| Scale taken from | Typical error | Worst error | Inside the stated ± |
|---|---|---|---|
| Sheet measured to 0.1 mm | 0.03 mm | 0.07 mm | 30 of 30 |
| Unmeasured A4, sheet exactly true to size | 0.01 mm | 0.05 mm | 27 of 27 |
| Unmeasured A4, sheet 1.1 mm too long | 0.19 mm | 0.29 mm | 3 of 3 |

These are dimensions between 12 and 90 mm, on nine scans: a block, a glossy block, a can, a ball, an L-shaped bracket (also as 12-megapixel photos), a small part, a sheet with curled corners and a sheet of the wrong size.

The other three were almost blank objects. Two were marked *Do not use for dimensions* and really were wrong by up to 0.7 mm. The third was refused with advice on what to change.

What limits the accuracy:

- **The paper.** A4 may be up to 2 mm off per side. Without a measured reference, no program can do better than that. This is why the ± is wide until you enter one.
- **Your reference.** The result cannot be better than the caliper or ruler reading you type in.
- **Size.** The errors grow with the object. Something that covers most of the sheet will not reach the figures above.
- **The object.** Blank, mirror-like, transparent, hairy or moving things cannot be measured this way.

No scanner is flawless, and this one is not either. For parts that must fit, check the critical dimensions with a caliper.

## Reading the result

- **Every dimension has a ±.** The true value should lie inside it about 95 times out of 100.
- **Orange areas were filled in, not measured** (press *Show measured areas*). Do not take dimensions from them.
- **The underside is not scanned.** It is taken to be flat where the walls were seen to reach the paper. Under a round shape such as a ball, the model simply ends where the photos stopped seeing it, and the page says how far above the paper that is.
- **"Not reliable"** appears in place of the ± when a scan fails its checks. Do not use those numbers.
- For a distance, click two parallel faces. For a diameter, click a round side. Both use thousands of points, so they are far more exact than two single points.
- Export as STL, 3MF, OBJ or PLY. All are in millimetres.

## Commands

```bash
uv run a4scan                              # start the program
uv run a4scan --dir ~/scans --port 8443    # other folder, fixed phone port
uv run a4scan process FOLDER               # rebuild a scan from FOLDER/photos
uv run pytest                              # unit tests
uv run python tests/make_bench.py          # render the accuracy test photos (about 2 hours)
uv run python tests/bench.py               # measure them and compare with the truth (about 1 hour)
```

## How it works

1. **Sheet**: the paper's outline is located in each photo to a few hundredths of a pixel, by fitting the exact shape of a blurred edge.
2. **Cameras**: the positions of all photos, the phone's lens distortion, the sheet's proportions and any curl in its corners are solved together, with matched surface details tying the photos to each other.
3. **Surface**: stereo matching between neighbouring photos finds the surface. Each point is then measured again on the full-size originals, using up to 16 photos at once.
4. **Second pass**: small patches of that surface are lined up between the photos to a fraction of a pixel and the camera positions are solved again from them. Every point is then measured once more with patches that follow the bend of the surface, so round objects do not come out too thin.
5. **Outline check**: points that would stick out over bare paper in several photos are removed, so edges are not smeared outwards.
6. **Dimensions** come from planes, cylinders and balls fitted to the measured points, never from the smoothed model.

## Privacy

- Photos go from your phone to your PC and stay there. Only the remote link passes them through anyone else.
- The PC page answers this PC only. The phone page needs the random key in its link, and can do nothing but send photos to the current scan.

## Licence

A4 Scan is free software under the [GNU General Public License, version 3](LICENSE). You may use, change and share it. If you share it, changed or not, it must stay under the same licence with its source code available. It comes with no warranty.

three.js is included under the MIT licence (`src/a4scan/web/three.LICENSE`).
