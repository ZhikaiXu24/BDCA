"""OpenGL studio for honest playback of recorded 3D robot states."""

import sys

import moderngl as gl
import numpy as np
from scipy.ndimage import gaussian_filter1d
from view_fk import fk

VS = """#version 330
in vec3 pos,normal;
in float kind,idx;
uniform mat4 bone[30];
uniform mat3 view;
uniform vec4 unit;
out vec3 N,P;
out float material;
void main(){
    mat4 m=bone[int(idx)];
    P=(m*vec4(pos,1)).xyz;
    vec3 v=view*P;
    gl_Position=vec4(v.x*unit.x,unit.z-v.y*unit.y,-v.z/3.0,1.);
    N=view*mat3(m)*normal;
    material=kind;
}"""
FS = """#version 330
in vec3 N,P;
in float material;
out vec4 pixel;
void main(){
    vec3 n=normalize(N);
    if(n.z<0.) n=-n;
    vec3 V=vec3(0.,0.,1.);
    vec3 L=normalize(vec3(-.64,.92,.78));
    vec3 F=normalize(vec3(.85,.41,-.15));
    float d=dot(n,L);
    float f=dot(n,F);
    vec3 r=reflect(-V,n);
    float rim=pow(1.-max(0.,n.z),3.8);
    float hi=pow(max(dot(n,normalize(V+L)),0.),36.);
    float edge=pow(max(dot(n,normalize(V+F)),0.),25.);
    float studio=smoothstep(.74,.91,dot(r,normalize(vec3(-.75,.82,.44))));
    float strip=smoothstep(.87,.99,r.x)*smoothstep(-.48,.43,r.y);
    float top=smoothstep(.65,1.,r.y);
    vec3 a=vec3(.079,.098,.13);
    vec3 b=vec3(.72,.755,.79);
    float ambient=.74+.13*n.y+.29*d+.12*max(f,0.)+.073*n.z;
    vec3 c=mix(a,b,material)*ambient;
    c+=vec3(.58,.74,.89)*(.19*rim+.15*edge+.11*top+.19*strip);
    c+=vec3(.95,.95,.96)*(.175*hi+.125*studio);
    c=1.-max(vec3(0.),1.-c);
    c*=.62+.38*smoothstep(-.025,.10,P.z);
    pixel=vec4(c,1.);
}"""
GROUND = """#version 330
uniform vec3 spread[9];
uniform vec2 size,origin,rightv,front;
uniform vec3 theme;
uniform float scale,elev,base;
out vec4 pixel;
void main(){
    vec2 pix=gl_FragCoord.xy;
    float x=(pix.x-size.x*.5)/scale;
    float y=(pix.y-base)/(scale*elev);
    vec2 w=rightv*x+front*y;
    vec2 uv=pix/size;
    float fade=smoothstep(.06,.89,uv.y);
    float sx=uv.x-.5;
    vec3 c=mix(vec3(.934,.947,.96),vec3(.785,.83,.88),fade)+.037*(1.-3.8*sx*sx);
    vec2 g=(w+origin)*2.;
    vec2 dist=abs(fract(g-.5)-.5)/max(fwidth(g),vec2(.00001));
    float grid=1.-smoothstep(.08,1.12,min(dist.x,dist.y));
    float plane=1.-smoothstep(.1,1.65,abs(y));
    c-=vec3(.061,.050,.046)*grid*plane;
    vec2 o=w-spread[0].xy;
    float shade=.092*exp(-dot(o,o)/.20);
    for(int i=1;i<9;i++){
        vec3 v=spread[i];
        float h=max(0.,v.z-.03);
        vec2 r=w-v.xy;
        float nearby=exp(-dot(r,r)/(.004+.07*h));
        shade+=.235*nearby*exp(-h*7.);
        vec2 b=r-vec2(.18,-.08)*h;
        shade+=.026*exp(-dot(b,b)/(.026+.10*h));
    }
    c-=vec3(1.,.94,.87)*shade;
    pixel=vec4(c,1.);
}"""


def visor_and_shadow(tree):
    """Non-colliding dark liner inside the open face shell for presentation only."""
    phi, theta = np.meshgrid(
        np.linspace(0.0, np.pi, 23), np.linspace(0.0, 2 * np.pi, 40, endpoint=False), indexing="ij"
    )
    dirs = np.stack(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=-1
    ).reshape(-1, 3)
    sizes = np.array([0.056, 0.046, 0.053])
    p = dirs * sizes + [0.010, 0.0, 0.393]
    n = dirs / sizes
    n /= np.linalg.norm(n, axis=1)[:, None]
    vertices = np.column_stack([p, n, np.zeros(len(p)), np.full(len(p), 15.0)])
    grid = np.arange(len(p)).reshape(phi.shape) + len(tree["vertices"])
    a, b = grid[:-1].ravel(), grid[1:].ravel()
    c, d = np.roll(grid[:-1], -1, axis=1).ravel(), np.roll(grid[1:], -1, axis=1).ravel()
    tris = np.vstack([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    return np.vstack([tree["vertices"], vertices]).astype("f"), np.vstack(
        [tree["triangles"], tris]
    ).astype("i")


class Actor:
    def __init__(self, states, tree, reference, contacts=None):
        self.q = states
        self.ref = reference
        self.contacts = contacts
        p, r = fk(states, tree)
        self.p = p
        self.bones = np.zeros((len(states), 30, 4, 4), dtype="f")
        self.bones[:, :, :3, :3] = r
        self.bones[:, :, :3, 3] = p
        self.bones[:, :, 3, 3] = 1.0
        # World-anchored grid, camera follows only the slow horizontal translation.
        self.focus = gaussian_filter1d(p[:, 0, :2], 10, axis=0, mode="nearest")
        self.tilt = np.rad2deg(np.arccos(np.clip(r[:, 0, 2, 2], -1, 1)))
        self.gap = np.abs(p[:, 6, 2] - p[:, 12, 2])
        self.drift = np.linalg.norm(states[:, :2] - reference[:, :2], axis=1)
        self.rmse = np.sqrt(np.mean((states[:, 7:] - reference[:, 7:]) ** 2, axis=1))
        self.heading = np.rad2deg(np.unwrap(np.arctan2(r[:, 0, 1, 0], r[:, 0, 0, 0])))
        self.joint_speed = np.abs(np.gradient(states[:, 7:], axis=0)).max(axis=1) * 50
        self.foot = np.zeros((len(states), 9, 3), "f")
        self.foot[:, 0] = p[:, 0]
        for j, body in enumerate((6, 12)):
            self.foot[:, 1 + 3 * j : 4 + 3 * j] = p[:, body, None] + np.einsum(
                "tij,kj->tki",
                r[:, body],
                [[-0.044, 0, -0.023], [0.036, 0, -0.023], [0.115, 0, -0.023]],
            )
        self.foot[:, 7:] = p[:, [4, 10]]


class Studio:
    def __init__(self, tree, width=800, height=610, samples=4):
        if sys.platform.startswith("linux"):
            from mesa import cpu_context

            ctx = cpu_context()
        else:
            ctx = gl.create_standalone_context()
        self.ctx = ctx
        self.w = width
        self.h = height
        self.fb = ctx.framebuffer(
            ctx.renderbuffer((width, height), samples=samples),
            ctx.depth_renderbuffer((width, height), samples=samples),
        )
        self.single = ctx.simple_framebuffer((width, height), components=4)
        self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        vertices, triangles = visor_and_shadow(tree)
        self.vao = ctx.vertex_array(
            self.prog,
            [(ctx.buffer(vertices), "3f 3f 1f 1f", "pos", "normal", "kind", "idx")],
            ctx.buffer(triangles),
        )
        self.ground = ctx.program(
            vertex_shader="""#version 330
        void main(){gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);}""",
            fragment_shader=GROUND,
        )
        self.back = ctx.vertex_array(self.ground, [])
        self.ground["size"].value = (width, height)

    def render(self, actor, i, angle=-12.0, elevation=10.0, height=1.78):
        center = actor.focus[i]
        scale = min(self.h / height, self.w / 1.82)
        base = 0.900 * self.h
        # GPU NDC is inverted vertically so a direct read yields a top-down frame.
        z = np.deg2rad(angle)
        a = np.deg2rad(elevation)
        front = np.array([np.sin(z), np.cos(z), 0.0])
        right = np.cross([0.0, 0.0, 1.0], front)
        up = np.array([0.0, 0.0, 1.0]) * np.cos(a) - front * np.sin(a)
        toward = front * np.cos(a) + [0.0, 0.0, np.sin(a)]
        view = np.array([right, up, toward], "f")
        bones = actor.bones[i].copy()
        bones[:, :2, 3] -= center
        spread = actor.foot[i].copy()
        spread[:, :2] -= center
        g = self.ground
        g["origin"].value = tuple(center)
        g["rightv"].value = tuple(right[:2])
        g["front"].value = tuple(front[:2])
        g["scale"].value = scale
        g["elev"].value = np.sin(a)
        g["base"].value = base
        g["spread"].write(spread)
        self.fb.use()
        self.fb.clear()
        self.ctx.disable(gl.DEPTH_TEST)
        self.back.render(vertices=3)
        self.ctx.enable(gl.DEPTH_TEST)
        self.prog["bone"].write(bones.transpose(0, 2, 1).copy())
        self.prog["view"].write(view.T.copy())
        self.prog["unit"].value = (
            2 * scale / self.w,
            2 * scale / self.h,
            2 * base / self.h - 1.0,
            0.0,
        )
        self.vao.render()
        self.ctx.copy_framebuffer(self.single, self.fb)
        return np.frombuffer(self.single.read(components=3, alignment=1), np.uint8).reshape(
            self.h, self.w, 3
        )
