// The overlay is a separate canvas. A selection never changes the pixels
// sampled for tracking and fitting. The text field is a keyboard alternative.
export function subjectBox(canvas,field,changed) {
    const context=canvas.getContext("2d");
    let dragging;
    function read() {
        const parts=field.value.trim().split(/[,\s]+/);
        if(parts.length!==4 || !parts.every(s=>/^\d+$/.test(s))) return null;
        const [x,y,r,b]=parts.map(Number);
        return x<r && y<b && r<=canvas.width && b<=canvas.height ? [x,y,r,b] : null;
    }
    function position(event) {
        const rect=canvas.getBoundingClientRect();
        const scale=Math.min(rect.width/canvas.width,rect.height/canvas.height);
        const point=(delta,side,n)=>Math.round(Math.max(0,Math.min(n,(delta-side/2)/scale+n/2)));
        return [point(event.clientX-rect.left,rect.width,canvas.width),
            point(event.clientY-rect.top,rect.height,canvas.height)];
    }
    function paint(box=read()) {
        const {width,height}=canvas;
        context.clearRect(0,0,width,height);
        if(!box) return;
        const [x,y,r,b]=box;
        context.fillStyle="rgba(5,9,15,.44)";
        context.fillRect(0,0,width,height);
        context.clearRect(x,y,r-x,b-y);
        const scale=Math.max(1,Math.min(width,height)/450);
        for(const [color,line] of [["#080b04",4],["#d2f84a",2]]) {
            context.strokeStyle=color;
            context.lineWidth=scale*line;
            context.strokeRect(x,y,r-x,b-y);
        }
    }
    function resize(event) {
        const [x,y]=position(event);
        const [a,b]=dragging.start;
        const box=[Math.min(x,a),Math.min(y,b),Math.max(x,a),Math.max(y,b)];
        field.value=box.join(", ");
        paint(box);
    }
    canvas.onpointerdown=event=>{
        if(dragging || event.button!==0) return;
        canvas.setPointerCapture(event.pointerId);
        dragging={id:event.pointerId,start:position(event),before:field.value};
        resize(event);
    };
    canvas.onpointermove=event=>{if(event.pointerId===dragging?.id) resize(event);};
    canvas.onpointerup=event=>{
        if(event.pointerId!==dragging?.id) return;
        resize(event);
        if(!read()) field.value=dragging.before;
        dragging=null;
        paint();
        changed();
    };
    canvas.onlostpointercapture=event=>{
        if(event.pointerId!==dragging?.id) return;
        field.value=dragging.before;
        dragging=null;
        paint();
    };
    field.oninput=()=>paint();
    field.onchange=changed;
    return {
        read,
        display(visible,width,height) {
            canvas.hidden=!visible;
            if(!visible) return;
            if(canvas.width!==width || canvas.height!==height) {
                canvas.width=width;
                canvas.height=height;
                field.value="";
            }
            paint();
        },
    };
}
