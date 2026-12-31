// One software renderer per worker. The record buffer can return to the
// inspector along with the pixels. No source image is involved in playback.
import { makeScenePainter } from "./scenes.js";

let current, paint;
self.onmessage = ({data}) => {
    const { id, width, records, options, lens, mode, turn, inspect } = data;
    try {
        if (current !== width) {
            paint = makeScenePainter(id, width);
            current = width;
        }
        const rgb = paint(records, options, lens, mode, turn);
        const rgba = new Uint8ClampedArray(width * width * 2);
        for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
            rgba[j] = rgb[i];
            rgba[j+1] = rgb[i+1];
            rgba[j+2] = rgb[i+2];
            rgba[j+3] = 255;
        }
        if (inspect) self.postMessage({ rgba, records }, [rgba.buffer, records.buffer]);
        else self.postMessage({ rgba }, [rgba.buffer]);
    } catch (error) {
        self.postMessage({ error: error.message });
    }
};
