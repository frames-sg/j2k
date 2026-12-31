# Missing-tile fixtures

A 64 x 48 RGB image in twelve 16 x 16 tiles, with every tile in one tile-part,
and copies that lack packets. All of them end with EOC. Each tile has nine
packets: one layer of three resolutions of three components.

The unsigned 8-bit samples at `(x, y)` are, modulo 256:

```text
R = 3*x + y
G = 2*y + x + 40
B = floor(x*y / 16) + 90
```

`generate.py` encodes them with OpenJPEG 2.5.4 (`opj_compress -t 16,16 -n 3`)
and edits the codestream:

```sh
./generate.py /path/to/opj_compress
```

| File | Contents | SHA-256 |
| --- | --- | --- |
| `sound.j2k` | As encoded; decodes to the samples exactly. | `597965ad31a527f066595b938d066dceb7e6f700ff350bc7184e3705fddfcbaf` |
| `one_absent.j2k` | Tile 5 has no tile-part. | `a95ec26c55581e59990ef16a62b8b24d4dc45b5ce20d380c36debae100c6aead` |
| `six_absent.j2k` | Tiles 1, 3, 5, 7, 9 and 11 have no tile-part. | `b4638544b2188a82649764e42794c288d4e4524b91665bc79907247a4f92d00a` |
| `one_emptied.j2k` | The tile-part of tile 5 ends after SOD. | `0170b137d9e0301453d2befd9ad64f9eb4c9ae6ffb4ebd35ea3c594a4640d05c` |
| `empty_packets.j2k` | Every packet is present and empty; decodes to mid-gray. | `bb88f4a6302b7d5e7e7fd83edb0ed9e13859d4a751be621ffeae9ebe4d89ae74` |
| `ppm_empty_packets.j2k` | The same with the packet headers in PPM, so every tile-part ends after SOD. | `ca1570327e8ea590e883ed08cea6ed7e3576697e51f52c23a809b837a7c8c8e3` |
| `ppm_one_without_packets.j2k` | The same, but PPM holds no packet header for tile 5. | `cbe3ca51cdaef8e55c39c06e0f49229927a59d0276c569a4a983b14b3f0516a6` |

The samples are generated for j2k and contain no externally sourced image
content.
