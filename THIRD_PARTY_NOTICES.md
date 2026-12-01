# Third-party notices

## Microsoft silicon-rans

The 128 rANS probability models at the start of
`crates/victory-formats/src/bcpack-tables.bin` (the first 2,304 bytes:
128 models x 9 u16 frequencies) are the `freq_table` of `mdu_minirans.v` in
Microsoft's public rANS reference decoder,
<https://github.com/microsoft/silicon-rans>, used under its licence:

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE
```

## MFG Unlocker (not included)

The optional MFG Unlocker integration (`apps/victory/src/mfg.rs`) loads **MFG Unlocker** by Michael Robles,
<https://github.com/dashdogy/MFG-Unlocker>, release v1.7.2. **It is not part of this repository or of its packages.**
`victory mfg install` (or the launcher's Install..., after the player agrees) downloads it from its author's GitHub
release into `%LOCALAPPDATA%\victory\mfg-unlocker` and keeps it only if its SHA-256 is the one its author published.

Its own code is under the MIT License (Copyright (c) 2026 Michael Robles). Its DLL embeds XeSS Frame Generation data
derived from Intel's XeSS SDK, which is Intel's work and not covered by the MIT License; it remains under Intel's
licence terms. MFG Unlocker is not made or supported by NVIDIA; NVIDIA does not offer DLSS Frame Generation on
GeForce RTX 20 and 30 cards.

## VIctory-NVIDIA's MFG Unlocker fetcher

`scripts/get-mfg-unlocker.ps1` is adapted from `scripts/get-mfg-unlocker.ps1` of
<https://github.com/trustno1-coder/VIctory-NVIDIA> (GPL-3.0-or-later, as this repository).
