// Scene-specific camera and blending conventions. All geometry, colors,
// timeline data and lens values come from the selected SplatReel file.
import { makePainter } from "./runtime/paint.js";

export const scenes = {
    moon: { name: "Moon tide", style: "light", width: 1280, poster: 0, turn: 32 },
    koi: { name: "Koi pond", style: "paint", width: 1280, poster: 42, turn: 0 },
    portrait: { name: "Portrait", style: "portrait", width: 1152, poster: 66, turn: 16 },
};

export function makeScenePainter(id, width) {
    const { style } = scenes[id];
    const height = width / 2;
    if (style !== "portrait") {
        const render = makePainter(width, height);
        return (records, options, lens, mode, degrees) =>
            render(records, options, lens, style, mode, degrees);
    }
    // Three views of a single set of decoded records, with no second
    // or third video. Each viewport retains the capture's aspect ratio.
    const panel = width / 3, rows = panel * 5 / 4, top = (height - rows) / 2;
    const paint = makePainter(panel, rows);
    const rgb = new Uint8ClampedArray(width * height * 3);
    for (let p = 0; p < rgb.length; p += 3) {
        rgb[p] = 5;
        rgb[p+1] = 9;
        rgb[p+2] = 15;
    }
    return (records, options, lens, mode, degrees = 0) => {
        for (let i = 0; i < 3; ++i) {
            const bytes = paint(records, options, lens, style, mode, degrees + 18 * (i-1));
            for (let j = 0; j < rows; ++j) {
                const p = j * panel * 3;
                rgb.set(bytes.subarray(p, p + panel * 3), 3 * ((j + top) * width + i * panel));
            }
        }
        return rgb;
    };
}
