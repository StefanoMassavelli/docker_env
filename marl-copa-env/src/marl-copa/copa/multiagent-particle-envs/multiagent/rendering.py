"""
2D rendering framework
"""
# OpenGL (pyglet) drawing used by MultiAgentEnv.render(); adapted from
# gym.envs.classic_control.rendering. Needs a display (or xvfb-run). The
# project's dashboard GIFs avoid it and draw with PIL instead.
from __future__ import division
import os
import six
import sys

if "Apple" in sys.version:
    if 'DYLD_FALLBACK_LIBRARY_PATH' in os.environ:
        os.environ['DYLD_FALLBACK_LIBRARY_PATH'] += ':/usr/lib'
        # (JDS 2016/04/15): avoid bug on Anaconda 2.3.0 / Yosemite

from gym.utils import reraise
from gym import error

try:
    import pyglet
except ImportError as e:
    reraise(suffix="HINT: you can install pyglet directly via 'pip install pyglet'. But if you really just want to install all Gym dependencies and not have to think about it, 'pip install -e .[all]' or 'pip install gym[all]' will do it.")

try:
    from pyglet.gl import *
except ImportError as e:
    reraise(prefix="Error occured while running `from pyglet.gl import *`",suffix="HINT: make sure you have OpenGL install. On Ubuntu, you can run 'apt-get install python-opengl'. If you're running on a server, you may need a virtual frame buffer; something like this should work: 'xvfb-run -s \"-screen 0 1400x900x24\" python <your_script.py>'")

import math
import numpy as np

RAD2DEG = 57.29577951308232

def get_display(spec):
    """Convert a display specification (such as :0) into an actual Display
    object.

    Pyglet only supports multiple Displays on Linux.
    """
    if spec is None:
        return None
    elif isinstance(spec, six.string_types):
        return pyglet.canvas.Display(spec)
    else:
        raise error.Error('Invalid display specification: {}. (Must be a string like :0 or None.)'.format(spec))

class Viewer(object):
    """A pyglet window holding geometries; renders them to the screen or to an RGB array."""
    def __init__(self, width, height, display=None):
        """Open a ``width`` x ``height`` window (optionally on another X display)."""
        display = get_display(display)

        self.width = width
        self.height = height

        self.window = pyglet.window.Window(width=width, height=height, display=display)
        self.window.on_close = self.window_closed_by_user
        self.geoms = []
        self.onetime_geoms = []
        self.transform = Transform()

        glEnable(GL_BLEND)
        # glEnable(GL_MULTISAMPLE)
        glEnable(GL_LINE_SMOOTH)
        # glHint(GL_LINE_SMOOTH_HINT, GL_DONT_CARE)
        glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)
        glLineWidth(2.0)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def close(self):
        """Close the window."""
        self.window.close()

    def window_closed_by_user(self):
        """Window close-button handler: just close the window."""
        self.close()

    def set_bounds(self, left, right, bottom, top):
        """Map the world rectangle [left, right] x [bottom, top] onto the window."""
        assert right > left and top > bottom
        scalex = self.width/(right-left)
        scaley = self.height/(top-bottom)
        self.transform = Transform(
            translation=(-left*scalex, -bottom*scaley),
            scale=(scalex, scaley))

    def add_geom(self, geom):
        """Add a geometry drawn on every frame."""
        self.geoms.append(geom)

    def add_onetime(self, geom):
        """Add a geometry drawn only on the next frame."""
        self.onetime_geoms.append(geom)

    def render(self, return_rgb_array=False):
        """Draw one frame.

        Args:
            return_rgb_array: Also read the frame back from the GPU.

        Returns:
            An RGB array of shape [height, width, 3] if requested, otherwise
            whether the window is still open.
        """
        glClearColor(0.6,0.6,0.6,0.1)
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()
        self.transform.enable()
        for geom in self.geoms:
            geom.render()
        for geom in self.onetime_geoms:
            geom.render()
        self.transform.disable()
        arr = None
        if return_rgb_array:
            buffer = pyglet.image.get_buffer_manager().get_color_buffer()
            image_data = buffer.get_image_data()
            arr = np.fromstring(image_data.data, dtype=np.uint8, sep='')
            # In https://github.com/openai/gym-http-api/issues/2, we
            # discovered that someone using Xmonad on Arch was having
            # a window of size 598 x 398, though a 600 x 400 window
            # was requested. (Guess Xmonad was preserving a pixel for
            # the boundary.) So we use the buffer height/width rather
            # than the requested one.
            arr = arr.reshape(buffer.height, buffer.width, 4)
            arr = arr[::-1,:,0:3]
        self.window.flip()
        self.onetime_geoms = []
        return arr

    # Convenience
    def draw_circle(self, radius=10, res=30, filled=True, **attrs):
        """Draw a circle on the next frame only."""
        geom = make_circle(radius=radius, res=res, filled=filled)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_polygon(self, v, filled=True, **attrs):
        """Draw a polygon on the next frame only."""
        geom = make_polygon(v=v, filled=filled)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_polyline(self, v, **attrs):
        """Draw an open polyline on the next frame only."""
        geom = make_polyline(v=v)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_line(self, start, end, **attrs):
        """Draw a line segment on the next frame only."""
        geom = Line(start, end)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def get_array(self):
        """Return the current window contents as an RGB array (flipped to image orientation)."""
        self.window.flip()
        image_data = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
        self.window.flip()
        arr = np.fromstring(image_data.data, dtype=np.uint8, sep='')
        arr = arr.reshape(self.height, self.width, 4)
        return arr[::-1,:,0:3]

def _add_attrs(geom, attrs):
    """Apply ``color`` / ``linewidth`` keyword attributes to a geometry."""
    if "color" in attrs:
        geom.set_color(*attrs["color"])
    if "linewidth" in attrs:
        geom.set_linewidth(attrs["linewidth"])

class Geom(object):
    """Base class of drawable shapes; holds a colour and a list of render attributes."""
    def __init__(self):
        """Start with opaque black and no extra attributes."""
        self._color=Color((0, 0, 0, 1.0))
        self.attrs = [self._color]
    def render(self):
        """Enable the attributes (in reverse order), draw the shape, then disable them."""
        for attr in reversed(self.attrs):
            attr.enable()
        self.render1()
        for attr in self.attrs:
            attr.disable()
    def render1(self):
        """Draw the shape itself (implemented by subclasses)."""
        raise NotImplementedError
    def add_attr(self, attr):
        """Add a render attribute such as a Transform."""
        self.attrs.append(attr)
    def set_color(self, r, g, b, alpha=1):
        """Set the RGBA colour of the shape."""
        self._color.vec4 = (r, g, b, alpha)

class Attr(object):
    """An OpenGL state change applied around drawing a geometry."""
    def enable(self):
        """Apply the state change."""
        raise NotImplementedError
    def disable(self):
        """Undo the state change (no-op by default)."""
        pass

class Transform(Attr):
    """Translation, rotation (radians) and scale applied to a geometry."""
    def __init__(self, translation=(0.0, 0.0), rotation=0.0, scale=(1,1)):
        """Store the initial translation, rotation and scale."""
        self.set_translation(*translation)
        self.set_rotation(rotation)
        self.set_scale(*scale)
    def enable(self):
        """Push the OpenGL matrix and apply translate, rotate, scale."""
        glPushMatrix()
        glTranslatef(self.translation[0], self.translation[1], 0) # translate to GL loc ppint
        glRotatef(RAD2DEG * self.rotation, 0, 0, 1.0)
        glScalef(self.scale[0], self.scale[1], 1)
    def disable(self):
        """Restore the previous OpenGL matrix."""
        glPopMatrix()
    def set_translation(self, newx, newy):
        """Set the translation."""
        self.translation = (float(newx), float(newy))
    def set_rotation(self, new):
        """Set the rotation in radians."""
        self.rotation = float(new)
    def set_scale(self, newx, newy):
        """Set the scale factors."""
        self.scale = (float(newx), float(newy))

class Color(Attr):
    """RGBA colour attribute."""
    def __init__(self, vec4):
        """Store the colour as an RGBA 4-tuple."""
        self.vec4 = vec4
    def enable(self):
        """Set the OpenGL drawing colour."""
        glColor4f(*self.vec4)

class LineStyle(Attr):
    """Dashed-line attribute (OpenGL line stipple pattern)."""
    def __init__(self, style):
        """Store the 16-bit stipple pattern."""
        self.style = style
    def enable(self):
        """Enable line stippling with the pattern."""
        glEnable(GL_LINE_STIPPLE)
        glLineStipple(1, self.style)
    def disable(self):
        """Disable line stippling."""
        glDisable(GL_LINE_STIPPLE)

class LineWidth(Attr):
    """Line width attribute."""
    def __init__(self, stroke):
        """Store the line width in pixels."""
        self.stroke = stroke
    def enable(self):
        """Set the OpenGL line width."""
        glLineWidth(self.stroke)

class Point(Geom):
    """A single point at the origin of its transform."""
    def __init__(self):
        """Create the point."""
        Geom.__init__(self)
    def render1(self):
        """Draw the point."""
        glBegin(GL_POINTS) # draw point
        glVertex3f(0.0, 0.0, 0.0)
        glEnd()

class FilledPolygon(Geom):
    """A filled polygon (convex polygons and triangles draw directly)."""
    def __init__(self, v):
        """Store the vertex list."""
        Geom.__init__(self)
        self.v = v
    def render1(self):
        """Fill the polygon, then draw a darker outline around it."""
        if   len(self.v) == 4 : glBegin(GL_QUADS)
        elif len(self.v)  > 4 : glBegin(GL_POLYGON)
        else: glBegin(GL_TRIANGLES)
        for p in self.v:
            glVertex3f(p[0], p[1],0)  # draw each vertex
        glEnd()

        color = (self._color.vec4[0] * 0.5, self._color.vec4[1] * 0.5, self._color.vec4[2] * 0.5, self._color.vec4[3] * 0.5)
        glColor4f(*color)
        glBegin(GL_LINE_LOOP)
        for p in self.v:
            glVertex3f(p[0], p[1],0)  # draw each vertex
        glEnd()

def make_circle(radius=10, res=30, filled=True):
    """Return a circle (filled polygon or outline) approximated by ``res`` vertices."""
    points = []
    for i in range(res):
        ang = 2*math.pi*i / res
        points.append((math.cos(ang)*radius, math.sin(ang)*radius))
    if filled:
        return FilledPolygon(points)
    else:
        return PolyLine(points, True)

def make_polygon(v, filled=True):
    """Return a filled polygon or a closed outline through the vertices ``v``."""
    if filled: return FilledPolygon(v)
    else: return PolyLine(v, True)

def make_polyline(v):
    """Return an open polyline through the vertices ``v``."""
    return PolyLine(v, False)

def make_capsule(length, width):
    """Return a rectangle with two semicircular ends (a capsule) of the given size."""
    l, r, t, b = 0, length, width/2, -width/2
    box = make_polygon([(l,b), (l,t), (r,t), (r,b)])
    circ0 = make_circle(width/2)
    circ1 = make_circle(width/2)
    circ1.add_attr(Transform(translation=(length, 0)))
    geom = Compound([box, circ0, circ1])
    return geom

class Compound(Geom):
    """Several geometries drawn together (sharing this geometry's attributes)."""
    def __init__(self, gs):
        """Store the parts; their own colour attributes are dropped."""
        Geom.__init__(self)
        self.gs = gs
        for g in self.gs:
            g.attrs = [a for a in g.attrs if not isinstance(a, Color)]
    def render1(self):
        """Draw every part."""
        for g in self.gs:
            g.render()

class PolyLine(Geom):
    """An open or closed line through a list of vertices."""
    def __init__(self, v, close):
        """Store the vertices and whether the line is closed."""
        Geom.__init__(self)
        self.v = v
        self.close = close
        self.linewidth = LineWidth(1)
        self.add_attr(self.linewidth)
    def render1(self):
        """Draw the line."""
        glBegin(GL_LINE_LOOP if self.close else GL_LINE_STRIP)
        for p in self.v:
            glVertex3f(p[0], p[1],0)  # draw each vertex
        glEnd()
    def set_linewidth(self, x):
        """Set the line width in pixels."""
        self.linewidth.stroke = x

class Line(Geom):
    """A straight line segment."""
    def __init__(self, start=(0.0, 0.0), end=(0.0, 0.0)):
        """Store the two end points."""
        Geom.__init__(self)
        self.start = start
        self.end = end
        self.linewidth = LineWidth(1)
        self.add_attr(self.linewidth)

    def render1(self):
        """Draw the segment."""
        glBegin(GL_LINES)
        glVertex2f(*self.start)
        glVertex2f(*self.end)
        glEnd()

class Image(Geom):
    """A textured rectangle showing an image file."""
    def __init__(self, fname, width, height):
        """Load the image ``fname`` and set its display size."""
        Geom.__init__(self)
        self.width = width
        self.height = height
        img = pyglet.image.load(fname)
        self.img = img
        self.flip = False
    def render1(self):
        """Draw the image centred on the origin."""
        self.img.blit(-self.width/2, -self.height/2, width=self.width, height=self.height)

# ================================================================

class SimpleImageViewer(object):
    """Minimal window that shows RGB arrays (e.g. camera images)."""
    def __init__(self, display=None):
        """Prepare a viewer; the window is created on the first imshow."""
        self.window = None
        self.isopen = False
        self.display = display
    def imshow(self, arr):
        """Show an RGB array of shape [height, width, 3] (uint8)."""
        if self.window is None:
            height, width, channels = arr.shape
            self.window = pyglet.window.Window(width=width, height=height, display=self.display)
            self.width = width
            self.height = height
            self.isopen = True
        assert arr.shape == (self.height, self.width, 3), "You passed in an image with the wrong number shape"
        image = pyglet.image.ImageData(self.width, self.height, 'RGB', arr.tobytes(), pitch=self.width * -3)
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()
        image.blit(0,0)
        self.window.flip()
    def close(self):
        """Close the window if it is open."""
        if self.isopen:
            self.window.close()
            self.isopen = False
    def __del__(self):
        """Close the window when the viewer is garbage collected."""
        self.close()
