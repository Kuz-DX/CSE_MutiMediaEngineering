"""You may replace the whole codec pipeline. Keep both entry points and both modes."""

import math
import numpy as np


# You may change, add or replace helpers and tables here. Use only the two imports above.
# The three full-resolution planes use QY for Y and QC for both Cb and Cr.
QY = np.array([
    [1, 2, 4, 4, 8, 8, 16, 64],
    [2, 2, 4, 4, 8, 8, 16, 64],
    [4, 4, 4, 4, 8, 8, 16, 64],
    [4, 4, 4, 4, 8, 8, 16, 64],
    [8, 8, 8, 8, 8, 8, 16, 64],
    [8, 8, 8, 8, 8, 8, 16, 64],
    [16, 16, 16, 16, 16, 16, 16, 64],
    [64, 64, 64, 64, 64, 64, 64, 64],
], dtype=np.float32)

QC = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float32)


def rgb_to_ycbcr(image):
    r, g, b = image.astype(np.float32).transpose(2, 0, 1)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.1687 * r - 0.3313 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.4187 * g - 0.0813 * b + 128
    return np.stack((y, cb, cr), axis=2)


def ycbcr_to_rgb(ycbcr):
    y, cb, cr = ycbcr.transpose(2, 0, 1)
    cb = cb - 128
    cr = cr - 128
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.stack((r, g, b), axis=2), 0, 255).astype(np.uint8)


def block_split(channel):
    """Replicate bottom/right edge samples to retain every input pixel."""
    h, w = channel.shape
    padded = np.pad(channel, ((0, -h % 8), (0, -w % 8)), mode="edge")
    ph, pw = padded.shape
    # Group pixels into blocks in left-to-right, top-to-bottom order.
    return padded.reshape(ph // 8, 8, pw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)


def merge_blocks(blocks, h, w):
    rows, cols = (h + 7) // 8, (w + 7) // 8
    padded = blocks.reshape(rows, cols, 8, 8).transpose(0, 2, 1, 3).reshape(rows * 8, cols * 8)
    return padded[:h, :w].astype(np.float32)


def make_dct_matrix():
    # The orthonormal 8-point DCT used by scipy.fftpack.dct(..., norm="ortho") in class.
    n = np.arange(8)
    k = np.arange(8)[:, None]
    matrix = np.cos((2 * n + 1) * k * math.pi / 16) * math.sqrt(2 / 8)
    matrix[0] = 1 / math.sqrt(8)
    return matrix


DCT = make_dct_matrix()


def dct2(blocks):
    # DCT @ block @ DCT.T, applied along the two spatial axes of every block.
    rows = np.einsum("ux,...xy->...uy", DCT, blocks)
    return np.einsum("...uy,vy->...uv", rows, DCT)


def idct2(blocks):
    # Inverse transform: DCT.T @ coefficients @ DCT.
    rows = np.einsum("ux,...uv->...xv", DCT, blocks)
    return np.einsum("...xv,vy->...xy", rows, DCT)


def scale_quant_table(table, scale):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Quantization scale must be positive and finite.")
    return table * scale


def zigzag_order():
    indices = []
    for diagonal in range(15):
        rows = list(range(max(0, diagonal - 7), min(diagonal, 7) + 1))
        if diagonal % 2 == 0:
            rows.reverse()
        for row in rows:
            col = diagonal - row
            indices.append(8 * row + col)
    return np.array(indices)


ZIGZAG = zigzag_order()


def zigzag(blocks):
    return blocks.reshape(-1, 64)[:, ZIGZAG]


def inverse_zigzag(scanned):
    flat = np.empty_like(scanned)
    flat[:, ZIGZAG] = scanned
    return flat.reshape(-1, 8, 8)


def run_length_encode_block(zz):
    """Use the classroom (zero run, value) convention, including a DC pair and EOB."""
    pairs = [(0, int(zz[0]))]
    zero_run = 0
    for value in zz[1:]:
        if value == 0:
            zero_run += 1
        else:
            pairs.append((zero_run, int(value)))
            zero_run = 0
    pairs.append((0, 0))
    return pairs


def encode_channel_with_rle(channel, table, scale=1.0):
    blocks = block_split(channel)
    coefficients = dct2(blocks - 128.0)
    quantized = np.rint(coefficients / scale_quant_table(table, scale)).astype(np.int32)
    payload = bytearray()
    for zz in zigzag(quantized):
        for run, value in run_length_encode_block(zz):
            # Each pair is one unsigned run byte and one signed, big-endian int16.
            payload.append(run)
            payload.extend(value.to_bytes(2, "big", signed=True))
    return bytes(payload)


def read_pair(payload, offset):
    if offset + 3 > len(payload):
        raise ValueError("Truncated RLE pair.")
    run = payload[offset]
    value = int.from_bytes(payload[offset + 1:offset + 3], "big", signed=True)
    return run, value, offset + 3


def run_length_decode_block(payload, offset, zz):
    # A first (0, 0) is a valid zero DC. Only a subsequent (0, 0) means EOB.
    run, zz[0], offset = read_pair(payload, offset)
    if run != 0:
        raise ValueError("The first pair of a block must contain its DC coefficient.")
    pos = 1
    while True:
        run, value, offset = read_pair(payload, offset)
        if (run, value) == (0, 0):
            return offset
        pos += run
        if value == 0 or pos >= 64:
            raise ValueError("Invalid AC pair in RLE block.")
        zz[pos] = value
        pos += 1


def decode_channel_from_rle(payload, offset, table, h, w, scale=1.0):
    count = ((h + 7) // 8) * ((w + 7) // 8)
    if count * 6 > len(payload) - offset:
        raise ValueError("There are fewer than two RLE pairs per required block.")
    scanned = np.zeros((count, 64), dtype=np.int32)
    for zz in scanned:
        offset = run_length_decode_block(payload, offset, zz)
    quantized = inverse_zigzag(scanned)
    coefficients = quantized * scale_quant_table(table, scale)
    return merge_blocks(idct2(coefficients) + 128.0, h, w), offset


def encode(image, mode):
    """Encode H×W×3 uint8 RGB in compact or fidelity mode. Return (nonempty bytes, JSON dict)."""
    # The two branches below are examples. Both may call your own shared or mode-specific helpers.
    h, w = image.shape[:2]
    if mode == "compact":
        # TODO (compact encoder): save bytes while limiting the PSNR loss.
        y_scale, c_scale = 1.0, 1.0
        ycbcr = rgb_to_ycbcr(image)
        y = encode_channel_with_rle(ycbcr[:, :, 0], QY, y_scale)
        cb = encode_channel_with_rle(ycbcr[:, :, 1], QC, c_scale)
        cr = encode_channel_with_rle(ycbcr[:, :, 2], QC, c_scale)
        return y + cb + cr, {"h": h, "w": w, "mode": 0, "scales": [y_scale, c_scale]}

    elif mode == "fidelity":
        # TODO (fidelity encoder): improve PSNR while limiting the size increase.
        y_scale, c_scale = 1.0, 1.0
        ycbcr = rgb_to_ycbcr(image)
        y = encode_channel_with_rle(ycbcr[:, :, 0], QY, y_scale)
        cb = encode_channel_with_rle(ycbcr[:, :, 1], QC, c_scale)
        cr = encode_channel_with_rle(ycbcr[:, :, 2], QC, c_scale)
        return y + cb + cr, {"h": h, "w": w, "mode": 1, "scales": [y_scale, c_scale]}

    raise ValueError("Expected compact or fidelity mode.")



def decode(bitstream, metadata):
    """Return an H×W×3 uint8 RGB array with the original dimensions using only the two inputs."""
    # Choose your own metadata keys. Use {} when the payload carries all the information.
    h, w = metadata["h"], metadata["w"]
    if type(h) is not int or type(w) is not int or h <= 0 or w <= 0:
        raise ValueError("Invalid image dimensions.")

    # This starter records the mode in the JSON header. Its bytes also count toward stream size.
    # A different codec can use its own payload format and metadata for both modes.
    if "mode" not in metadata and "y_scale" in metadata and "c_scale" in metadata:
        # The original classroom stream used the same RLE format with no mode tag.
        metadata = dict(metadata, mode=0, scales=[metadata["y_scale"], metadata["c_scale"]])
    mode_id = metadata.get("mode")
    if type(mode_id) is not int:
        raise ValueError("Expected an integer mode ID in the stream.")

    if mode_id == 0:  # compact
        # TODO (compact decoder): reverse the compact encoder's steps.
        y_scale, c_scale = metadata["scales"]
        y, offset = decode_channel_from_rle(bitstream, 0, QY, h, w, y_scale)
        cb, offset = decode_channel_from_rle(bitstream, offset, QC, h, w, c_scale)
        cr, offset = decode_channel_from_rle(bitstream, offset, QC, h, w, c_scale)

    elif mode_id == 1:  # fidelity
        # TODO (fidelity decoder): reverse the fidelity encoder's steps.
        y_scale, c_scale = metadata["scales"]
        y, offset = decode_channel_from_rle(bitstream, 0, QY, h, w, y_scale)
        cb, offset = decode_channel_from_rle(bitstream, offset, QC, h, w, c_scale)
        cr, offset = decode_channel_from_rle(bitstream, offset, QC, h, w, c_scale)

    else:
        raise ValueError("Unknown mode ID in the stream.")

    if offset != len(bitstream):
        raise ValueError("Trailing bytes after the three RLE channels.")
    return ycbcr_to_rgb(np.stack((y, cb, cr), axis=2))
