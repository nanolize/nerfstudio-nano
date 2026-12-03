from __future__ import annotations

import warnings
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Generic, List, Literal, Optional, Tuple, TYPE_CHECKING
from typing_extensions import TypeVar, LiteralString
from viser import ViserServer
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.viewer.utils import client_camera_state, get_camera

if TYPE_CHECKING:
    from nerfstudio.viewer.viewer import Viewer

TValue = TypeVar("TValue")
TString = TypeVar("TString", default=str, bound=str)
IntOrFloat = TypeVar("IntOrFloat", int, float)
TLiteralString = TypeVar("TLiteralString", bound=LiteralString)


def _noop(element):
    pass


@dataclass
class ViewerClick:
    origin: Tuple[float, float, float]
    direction: Tuple[float, float, float]
    screen_pos: Tuple[float, float]


@dataclass
class ViewerRectSelect:
    min_bounds: Tuple[float, float]
    max_bounds: Tuple[float, float]


class ViewerControl:
    def _setup(self, viewer: Viewer):
        self.viewer, self.viser_server = viewer, viewer.viser_server

    def set_pose(self, position: Optional[Tuple[float, float, float]] = None,
                 look_at: Optional[Tuple[float, float, float]] = None, instant: bool = False):
        raise NotImplementedError

    def set_fov(self, fov):
        raise NotImplementedError

    def set_crop(self, min_point: Tuple[float, float, float], max_point: Tuple[float, float, float]):
        raise NotImplementedError

    def get_camera(self, img_height: int, img_width: int, client_id: Optional[int] = None) -> Optional[Cameras]:
        connected = self.viser_server.get_clients()
        if not connected:
            return None
        from nerfstudio.viewer.viewer import VISER_NERFSTUDIO_SCALE_RATIO
        chosen = connected[client_id or next(iter(connected))]
        return get_camera(client_camera_state(chosen, VISER_NERFSTUDIO_SCALE_RATIO), img_height, img_width)

    def register_click_cb(self, cb: Callable):
        CONSOLE.log("`register_click_cb` is deprecated, use `register_pointer_cb` instead.")
        self.register_pointer_cb("click", cb)

    def register_pointer_cb(self, event_type: Literal["click", "rect-select"],
                            cb: Callable[[ViewerClick], None] | Callable[[ViewerRectSelect], None],
                            removed_cb: Optional[Callable[[], None]] = None):
        from nerfstudio.viewer.viewer import VISER_NERFSTUDIO_SCALE_RATIO

        def dispatch(event):
            if event.event_type != event_type:
                raise ValueError(f"Expected event type {event_type}, got {event.event_type}")
            if event_type == "rect-select":
                selection = ViewerRectSelect(*event.screen_pos)
            elif event_type == "click":
                assert event.ray_origin is not None and event.ray_direction is not None, "Origin and direction should not be None for click event."
                origin = tuple(coord / VISER_NERFSTUDIO_SCALE_RATIO for coord in event.ray_origin)
                assert len(origin) == 3
                selection = ViewerClick(origin, event.ray_direction, event.screen_pos[0])
            else:
                raise ValueError(f"Unknown event type: {event.event_type}")
            cb(selection)

        with warnings.catch_warnings(record=True) as caught:
            self.viser_server.scene.on_pointer_event(event_type=event_type)(dispatch)
        if caught:
            warnings.warn("A ScenePointer callback has already been registered for this event type. "
                          "The new callback will override the existing one.")
        if removed_cb is not None:
            self.viser_server.scene.on_pointer_callback_removed(removed_cb)

    def unregister_click_cb(self, cb: Optional[Callable] = None):
        warnings.warn("`unregister_click_cb` is deprecated, use `unregister_pointer_cb` instead.")
        if cb is not None:
            warnings.warn("cb argument is ignored in unregister_click_cb.")
        self.unregister_pointer_cb()

    def unregister_pointer_cb(self):
        self.viser_server.scene.remove_pointer_callback()

    @property
    def server(self):
        return self.viser_server


class ViewerElement(Generic[TValue]):
    def __init__(self, name: str, disabled: bool = False, visible: bool = True, cb_hook: Callable = _noop) -> None:
        self.name, self.disabled, self.visible, self.cb_hook = name, disabled, visible, cb_hook
        self.gui_handle = None

    @abstractmethod
    def _create_gui_handle(self, viser_server: ViserServer) -> None:
        pass

    def remove(self) -> None:
        handle, self.gui_handle = self.gui_handle, None
        if handle is not None:
            handle.remove()

    def set_hidden(self, hidden: bool) -> None:
        self.set_visible(not hidden)

    def set_visible(self, visible: bool) -> None:
        assert self.gui_handle is not None
        self.gui_handle.visible = visible

    def set_disabled(self, disabled: bool) -> None:
        assert self.gui_handle is not None
        self.gui_handle.disabled = disabled

    def _connect(self, server, click=False):
        self._create_gui_handle(server)
        assert self.gui_handle is not None
        register = self.gui_handle.on_click if click else self.gui_handle.on_update
        register(lambda event: self.cb_hook(self))

    @abstractmethod
    def install(self, viser_server: ViserServer) -> None:
        pass


class ViewerButton(ViewerElement[bool]):
    def __init__(self, name: str, cb_hook: Callable[[ViewerButton], Any], disabled: bool = False, visible: bool = True):
        super().__init__(name, disabled, visible, cb_hook)

    def _create_gui_handle(self, viser_server: ViserServer) -> None:
        self.gui_handle = viser_server.gui.add_button(label=self.name, visible=self.visible, disabled=self.disabled)

    def install(self, viser_server: ViserServer) -> None:
        self._connect(viser_server, click=True)


class ViewerParameter(ViewerElement[TValue], Generic[TValue]):
    def __init__(self, name: str, default_value: TValue, disabled: bool = False,
                 visible: bool = True, cb_hook: Callable = _noop) -> None:
        super().__init__(name, disabled, visible, cb_hook)
        self.default_value = default_value

    def install(self, viser_server: ViserServer) -> None:
        self._connect(viser_server)

    @property
    def value(self) -> TValue:
        return self.default_value if self.gui_handle is None else self.gui_handle.value

    @value.setter
    def value(self, value: TValue) -> None:
        target = self if self.gui_handle is None else self.gui_handle
        setattr(target, "default_value" if target is self else "value", value)

    def _field(self, factory, *args, once=True, **kwargs):
        if once:
            assert self.gui_handle is None, "gui_handle should be initialized once"
        self.gui_handle = factory(self.name, *args, disabled=self.disabled,
                                  visible=self.visible, hint=self.hint, **kwargs)


class ViewerSlider(ViewerParameter[IntOrFloat], Generic[IntOrFloat]):
    def __init__(self, name: str, default_value: IntOrFloat, min_value: IntOrFloat, max_value: IntOrFloat,
                 step: IntOrFloat = 0.1, disabled: bool = False, visible: bool = True,
                 cb_hook: Callable[[ViewerSlider], Any] = _noop, hint: Optional[str] = None):
        assert isinstance(default_value, (int, float))
        super().__init__(name, default_value, disabled, visible, cb_hook)
        self.min, self.max, self.step, self.hint = min_value, max_value, step, hint

    def _create_gui_handle(self, viser_server: ViserServer) -> None:
        self._field(viser_server.gui.add_slider, self.min, self.max, self.step, self.default_value)


class _SimpleField(ViewerParameter[TValue]):
    accepted = object

    def __init__(self, name: str, default_value: TValue, disabled: bool = False, visible: bool = True,
                 cb_hook: Callable = _noop, hint: Optional[str] = None):
        assert isinstance(default_value, self.accepted)
        super().__init__(name, default_value, disabled, visible, cb_hook)
        self.hint = hint


class ViewerText(_SimpleField[str]):
    accepted = str

    def _create_gui_handle(self, viser_server: ViserServer) -> None:
        self._field(viser_server.gui.add_text, self.default_value)


class ViewerNumber(_SimpleField[IntOrFloat], Generic[IntOrFloat]):
    accepted = (float, int)

    def _create_gui_handle(self, viser_server: ViserServer) -> None:
        self._field(viser_server.gui.add_number, self.default_value)


class ViewerCheckbox(_SimpleField[bool]):
    accepted = bool

    def _create_gui_handle(self, viser_server: ViserServer) -> None:
        self._field(viser_server.gui.add_checkbox, self.default_value)


class ViewerDropdown(_SimpleField[TString], Generic[TString]):
    def __init__(self, name: str, default_value: TString, options: List[TString], disabled: bool = False,
                 visible: bool = True, cb_hook: Callable[[ViewerDropdown], Any] = _noop, hint: Optional[str] = None):
        assert default_value in options
        super().__init__(name, default_value, disabled, visible, cb_hook, hint)
        self.options = options

    def _create_gui_handle(self, viser_server: ViserServer) -> None:
        self._field(viser_server.gui.add_dropdown, self.options, self.default_value)

    def set_options(self, new_options: List[TString]) -> None:
        self.options = new_options
        if self.gui_handle is not None:
            self.gui_handle.options = new_options


class ViewerButtonGroup(ViewerParameter[TString], Generic[TString]):
    def __init__(self, name: str, default_value: TString, options: List[TString], visible: bool = True,
                 cb_hook: Callable[[ViewerDropdown], Any] = _noop):
        super().__init__(name, default_value, False, visible, cb_hook)
        self.options = options

    def _create_gui_handle(self, viser_server: ViserServer) -> None:
        assert self.gui_handle is None, "gui_handle should be initialized once"
        self.gui_handle = viser_server.gui.add_button_group(self.name, self.options, visible=self.visible)

    def install(self, viser_server: ViserServer) -> None:
        self._connect(viser_server, click=True)


class ViewerRGB(_SimpleField[Tuple[int, int, int]]):
    def __init__(self, name, default_value: Tuple[int, int, int], disabled=False, visible=True,
                 cb_hook: Callable[[ViewerRGB], Any] = _noop, hint: Optional[str] = None):
        assert len(default_value) == 3
        super().__init__(name, default_value, disabled, visible, cb_hook, hint)

    def _create_gui_handle(self, viser_server: ViserServer) -> None:
        self._field(viser_server.gui.add_rgb, self.default_value, once=False)


class ViewerVec3(_SimpleField[Tuple[float, float, float]]):
    def __init__(self, name, default_value: Tuple[float, float, float], step=0.1, disabled=False, visible=True,
                 cb_hook: Callable[[ViewerVec3], Any] = _noop, hint: Optional[str] = None):
        assert len(default_value) == 3
        super().__init__(name, default_value, disabled, visible, cb_hook, hint)
        self.step = step

    def _create_gui_handle(self, viser_server: ViserServer) -> None:
        self._field(viser_server.gui.add_vector3, self.default_value, step=self.step, once=False)
