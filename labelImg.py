#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import codecs
import distutils.spawn
import os.path
import platform
import re
import sys
import subprocess
import shutil
import webbrowser as wb

from functools import partial
from collections import defaultdict

try:
    from PyQt5.QtGui import *
    from PyQt5.QtCore import *
    from PyQt5.QtWidgets import *
except ImportError:
    # needed for py3+qt4
    # Ref:
    # http://pyqt.sourceforge.net/Docs/PyQt4/incompatible_apis.html
    # http://stackoverflow.com/questions/21217399/pyqt4-qtcore-qvariant-object-instead-of-a-string
    if sys.version_info.major >= 3:
        import sip
        sip.setapi('QVariant', 2)
    from PyQt4.QtGui import *
    from PyQt4.QtCore import *

from libs.combobox import ComboBox
from libs.resources import *
from libs.constants import *
from libs.utils import *
from libs.settings import Settings
from libs.shape import Shape, DEFAULT_LINE_COLOR, DEFAULT_FILL_COLOR
from libs.stringBundle import StringBundle
from libs.canvas import Canvas
from libs.zoomWidget import ZoomWidget
from libs.labelDialog import LabelDialog
from libs.colorDialog import ColorDialog
from libs.labelFile import LabelFile, LabelFileError, LabelFileFormat
from libs.toolBar import ToolBar
from libs.pascal_voc_io import PascalVocReader
from libs.pascal_voc_io import XML_EXT
from libs.yolo_io import YoloReader
from libs.yolo_io import TXT_EXT
from libs.create_ml_io import CreateMLReader
from libs.create_ml_io import JSON_EXT
from libs.ustr import ustr
from libs.hashableQListWidgetItem import HashableQListWidgetItem
from libs.yolo_class_manager import YoloClassManager
from libs.yolo_class_manager_panel import YoloClassManagerPanel
from libs.dataset_analysis_page import DatasetAnalysisPage
from libs.auto_annotate import (
    AI_BOX_FILL_COLOR, AI_BOX_LINE_COLOR, AutoAnnotateWorker,
    BatchAutoAnnotateWorker, build_proposal_records)
from libs.auto_annotate_panel import (
    MODE_CUSTOM_YOLO, MODE_ZERO_SHOT, AutoAnnotateConfigDialog,
    BatchAnnotateProgressDialog)
from libs.annotation_review import (
    PENDING_SUFFIX, discard_pending, is_pending, mark_pending, mark_reviewed,
    pending_annotation_path, pending_details, remove_pending_record)
from libs.zero_shot_detector import (
    DEFAULT_BOX_THRESHOLD, DEFAULT_TEXT_THRESHOLD, ZERO_SHOT_MODELS,
    parse_classes)

__appname__ = 'LabelImg Extended'

FILE_STATE_ROLE = Qt.UserRole + 1
FILE_STATE_UNANNOTATED = u'unannotated'
FILE_STATE_AI_PENDING = u'ai_pending'
FILE_STATE_ANNOTATED = u'annotated'


class WindowMixin(object):

    def menu(self, title, actions=None):
        menu = self.menuBar().addMenu(title)
        if actions:
            add_actions(menu, actions)
        return menu

    def toolbar(self, title, actions=None):
        toolbar = ToolBar(title)
        toolbar.setObjectName(u'%sToolBar' % title)
        # toolbar.setOrientation(Qt.Vertical)
        toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        if actions:
            add_actions(toolbar, actions)
        self.addToolBar(Qt.LeftToolBarArea, toolbar)
        return toolbar


class MainWindow(QMainWindow, WindowMixin):
    FIT_WINDOW, FIT_WIDTH, MANUAL_ZOOM = list(range(3))

    def __init__(self, default_filename=None, default_prefdef_class_file=None, default_save_dir=None):
        super(MainWindow, self).__init__()
        self.setWindowTitle(__appname__)

        # Load setting in the main thread
        self.settings = Settings()
        self.settings.load()
        settings = self.settings

        self.os_name = platform.system()

        # Load string bundle for i18n
        self.string_bundle = StringBundle.get_bundle()
        get_str = lambda str_id: self.string_bundle.get_string(str_id)

        # Save as Pascal voc xml
        self.default_save_dir = default_save_dir
        self.label_file_format = settings.get(SETTING_LABEL_FILE_FORMAT, LabelFileFormat.PASCAL_VOC)

        # For loading all image under a directory
        self.m_img_list = []
        self.dir_name = None
        self.label_hist = []
        self.last_open_dir = None
        self.cur_img_idx = 0
        self.img_count = 1

        # Whether we need to save or not.
        self.dirty = False
        self.is_negative_image = False
        self.yolo_warning_count = 0

        self._no_selection_slot = False
        self._beginner = True
        self.screencast = "https://youtu.be/p0nR2YsCY_U"

        # Load predefined classes to the list
        self.load_predefined_classes(default_prefdef_class_file)

        # Main widgets and related state.
        self.label_dialog = LabelDialog(parent=self, list_item=self.label_hist)

        self.items_to_shapes = {}
        self.shapes_to_items = {}
        self.prev_label_text = ''

        list_layout = QVBoxLayout()
        list_layout.setContentsMargins(0, 0, 0, 0)

        # Create a widget for using default label
        self.use_default_label_checkbox = QCheckBox(get_str('useDefaultLabel'))
        self.use_default_label_checkbox.setChecked(False)
        self.default_label_text_line = QLineEdit()
        use_default_label_qhbox_layout = QHBoxLayout()
        use_default_label_qhbox_layout.addWidget(self.use_default_label_checkbox)
        use_default_label_qhbox_layout.addWidget(self.default_label_text_line)
        use_default_label_container = QWidget()
        use_default_label_container.setLayout(use_default_label_qhbox_layout)

        # Create a widget for edit and diffc button
        self.diffc_button = QCheckBox(get_str('useDifficult'))
        self.diffc_button.setChecked(False)
        self.diffc_button.stateChanged.connect(self.button_state)
        self.edit_button = QToolButton()
        self.edit_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.annotation_status_label = QLabel()
        self.annotation_status_label.setAlignment(Qt.AlignCenter)
        self.annotation_status_label.setMinimumHeight(24)

        # Add some of widgets to list_layout
        list_layout.addWidget(self.edit_button)
        list_layout.addWidget(self.diffc_button)
        list_layout.addWidget(use_default_label_container)

        # Create and add combobox for showing unique labels in group
        self.combo_box = ComboBox(self)
        list_layout.addWidget(self.combo_box)
        list_layout.addWidget(self.annotation_status_label)

        # Create and add a widget for showing current label items
        self.label_list = QListWidget()
        label_list_container = QWidget()
        label_list_container.setLayout(list_layout)
        self.label_list.itemActivated.connect(self.label_selection_changed)
        self.label_list.itemSelectionChanged.connect(self.label_selection_changed)
        self.label_list.itemDoubleClicked.connect(self.edit_label)
        # Connect to itemChanged to detect checkbox changes.
        self.label_list.itemChanged.connect(self.label_item_changed)
        # Geometry is shown on every row, so give the list enough room for the
        # compact x/y/w/h/area suffix without consuming too much canvas space.
        self.label_list.setMinimumWidth(360)
        list_layout.addWidget(self.label_list)



        self.dock = QDockWidget(get_str('boxLabelText'), self)
        self.dock.setObjectName(get_str('labels'))
        self.dock.setWidget(label_list_container)

        self.class_manager_panel = YoloClassManagerPanel(
            self, self.yolo_classes_changed)
        self.class_dock = QDockWidget(u'Classes Manage', self)
        self.class_dock.setObjectName(u'classes_manage')
        self.class_dock.setWidget(self.class_manager_panel)
        class_title_widget = QWidget()
        class_title_widget.setStyleSheet(
            u'background-color: #e8f5e9; border-bottom: 1px solid #a5d6a7;')
        class_title_layout = QHBoxLayout(class_title_widget)
        class_title_layout.setContentsMargins(8, 4, 8, 4)
        self.class_dock_title_label = QLabel(u'Classes Manage')
        self.class_dock_title_label.setStyleSheet(
            u'font-weight: bold; color: #1b5e20; border: none;')
        class_title_layout.addWidget(self.class_dock_title_label)
        class_title_layout.addStretch(1)
        self.class_dock.setTitleBarWidget(class_title_widget)

        # Auto-annotate (zero-shot detection with manual approval).
        self.auto_proposals = []
        self.auto_annotate_thread = None
        self.auto_annotate_worker = None
        self.batch_auto_annotate_running = False
        self._batch_ui_state = None
        saved_auto_model = ustr(
            settings.get(SETTING_AUTO_ANNOTATE_MODEL, u'tiny'))
        if saved_auto_model not in ZERO_SHOT_MODELS:
            saved_auto_model = u'tiny'
        saved_auto_mode = ustr(settings.get(
            SETTING_AUTO_ANNOTATE_MODE, MODE_ZERO_SHOT))
        if saved_auto_mode not in (MODE_ZERO_SHOT, MODE_CUSTOM_YOLO):
            saved_auto_mode = MODE_ZERO_SHOT
        saved_auto_device = ustr(settings.get(
            SETTING_AUTO_ANNOTATE_DEVICE, u'cpu')).lower()
        if saved_auto_device not in (u'cpu', u'cuda'):
            saved_auto_device = u'cpu'
        self.auto_annotate_configured = False
        self.auto_annotate_running = False
        self.auto_annotate_cancel_requested = False
        self.auto_annotate_terminal_received = False
        self.auto_review_pending = False
        self.auto_annotate_params = {
            'mode': saved_auto_mode,
            'device': saved_auto_device,
            'classes': [],
            'model': saved_auto_model,
            'box_threshold': float(settings.get(
                SETTING_AUTO_ANNOTATE_BOX_THRESHOLD,
                DEFAULT_BOX_THRESHOLD)),
            'text_threshold': float(settings.get(
                SETTING_AUTO_ANNOTATE_TEXT_THRESHOLD,
                DEFAULT_TEXT_THRESHOLD)),
            'custom_model_path': ustr(settings.get(
                SETTING_AUTO_ANNOTATE_CUSTOM_MODEL_PATH, u'')),
            'confidence_threshold': float(settings.get(
                SETTING_AUTO_ANNOTATE_CONFIDENCE_THRESHOLD, 0.25)),
            'iou_threshold': float(settings.get(
                SETTING_AUTO_ANNOTATE_IOU_THRESHOLD, 0.70)),
        }
        self.auto_annotate_dialog = AutoAnnotateConfigDialog(self)
        self.batch_progress_dialog = BatchAnnotateProgressDialog(self)
        self.batch_progress_dialog.cancel_requested.connect(
            self.cancel_auto_annotate)

        self.file_list_widget = QListWidget()
        self.file_list_widget.itemDoubleClicked.connect(self.file_item_double_clicked)
        self.file_filter_combo = QComboBox()
        self.file_filter_combo.addItem(u'All / 全部', u'all')
        self.file_filter_combo.addItem(u'Annotated / 已标注', u'annotated')
        self.file_filter_combo.addItem(
            u'AI Pending / AI待审核', u'ai_pending')
        self.file_filter_combo.addItem(u'Unannotated / 未标注', u'unannotated')
        self.active_file_filter = u'all'
        self.file_filter_combo.currentIndexChanged.connect(
            self.file_filter_changed)
        file_filter_layout = QHBoxLayout()
        file_filter_layout.setContentsMargins(4, 2, 4, 2)
        file_filter_layout.addWidget(QLabel(u'Filter / 筛选'))
        file_filter_layout.addWidget(self.file_filter_combo, 1)
        file_list_layout = QVBoxLayout()
        file_list_layout.setContentsMargins(0, 0, 0, 0)
        file_list_layout.addLayout(file_filter_layout)
        file_list_layout.addWidget(self.file_list_widget)
        file_list_container = QWidget()
        file_list_container.setLayout(file_list_layout)
        self.file_dock = QDockWidget(get_str('fileList'), self)
        self.file_dock.setObjectName(get_str('files'))
        self.file_dock.setWidget(file_list_container)
        file_title_widget = QWidget()
        file_title_widget.setStyleSheet(
            u'background-color: #e3f2fd; border-bottom: 1px solid #90caf9;')
        file_title_layout = QHBoxLayout(file_title_widget)
        file_title_layout.setContentsMargins(8, 4, 8, 4)
        self.file_dock_title_label = QLabel(get_str('fileList'))
        self.file_dock_title_label.setStyleSheet(
            u'font-weight: bold; color: #0d47a1; border: none;')
        self.file_count_label = QLabel(u'All 0/0')
        self.file_count_label.setStyleSheet(
            u'font-weight: bold; color: #0d47a1; border: none;')
        self.file_count_label.setToolTip(
            u'Current image position / images in the active filter')
        file_title_layout.addWidget(self.file_dock_title_label)
        file_title_layout.addStretch(1)
        file_title_layout.addWidget(self.file_count_label)
        self.file_dock.setTitleBarWidget(file_title_widget)

        self.zoom_widget = ZoomWidget()
        self.color_dialog = ColorDialog(parent=self)

        self.canvas = Canvas(parent=self)
        self.canvas.zoomRequest.connect(self.zoom_request)
        self.canvas.set_drawing_shape_to_square(settings.get(SETTING_DRAW_SQUARE, False))

        scroll = QScrollArea()
        scroll.setWidget(self.canvas)
        scroll.setWidgetResizable(True)
        self.scroll_bars = {
            Qt.Vertical: scroll.verticalScrollBar(),
            Qt.Horizontal: scroll.horizontalScrollBar()
        }
        self.scroll_area = scroll
        self.canvas.scrollRequest.connect(self.scroll_request)

        self.canvas.newShape.connect(self.new_shape)
        self.canvas.shapeMoved.connect(self.shape_moved)
        self.canvas.selectionChanged.connect(self.shape_selection_changed)
        self.canvas.drawingPolygon.connect(self.toggle_drawing_sensitive)

        self.analysis_page = DatasetAnalysisPage(self)
        self.analysis_page.back_requested.connect(self.show_annotation_page)
        self.central_stack = QStackedWidget()
        self.central_stack.addWidget(scroll)
        self.central_stack.addWidget(self.analysis_page)
        self.auto_annotate_bar = QWidget()
        self.auto_annotate_bar.setObjectName(u'autoAnnotateBar')
        self.auto_annotate_bar.setStyleSheet(
            u'#autoAnnotateBar { background: #f5f6f8; '
            u'border-top: 1px solid #d7dbe2; } '
            u'#autoAnnotateBar QPushButton { min-height: 30px; '
            u'padding: 2px 14px; font-weight: 600; } '
            u'#autoApproveNextButton:enabled { color: white; '
            u'background: #7b1fa2; border: 1px solid #6a1b9a; '
            u'border-radius: 4px; } '
            u'#autoClearAiButton:enabled { color: #b23c17; '
            u'background: #fff8f3; border: 1px solid #ef9a73; '
            u'border-radius: 4px; }')
        auto_bar_layout = QHBoxLayout(self.auto_annotate_bar)
        auto_bar_layout.setContentsMargins(8, 5, 8, 5)
        auto_bar_layout.setSpacing(8)
        self.auto_run_button = QPushButton(u'Annotate Current Image')
        self.auto_clear_ai_button = QPushButton(u'Clear AI Annotations')
        self.auto_approve_next_button = QPushButton(u'Approve & Next')
        self.auto_clear_ai_button.setObjectName(u'autoClearAiButton')
        self.auto_approve_next_button.setObjectName(
            u'autoApproveNextButton')
        self.auto_run_button.setToolTip(
            u'Annotate the current image and save it as AI Pending for review')
        self.auto_approve_next_button.setToolTip(
            u'Approve the current AI Pending annotation and open the next image')
        self.auto_clear_ai_button.setToolTip(
            u'Remove AI-origin boxes and leave AI Pending review; manual '
            u'boxes are kept as normal annotations')
        for button in (self.auto_run_button, self.auto_clear_ai_button,
                       self.auto_approve_next_button):
            button.setEnabled(False)
            auto_bar_layout.addWidget(button, 1)
        self.auto_run_button.clicked.connect(
            self.run_configured_auto_annotate)
        self.auto_clear_ai_button.clicked.connect(
            self.clear_current_ai_annotations)
        self.auto_approve_next_button.clicked.connect(
            partial(self.confirm_ai_review, advance=True))

        central_widget = QWidget()
        central_layout = QVBoxLayout(central_widget)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.central_stack, 1)
        central_layout.addWidget(self.auto_annotate_bar)
        self.setCentralWidget(central_widget)
        self.analysis_mode = False
        self._analysis_ui_state = None
        self.addDockWidget(Qt.RightDockWidgetArea, self.class_dock)
        self.addDockWidget(Qt.RightDockWidgetArea, self.dock)
        self.addDockWidget(Qt.RightDockWidgetArea, self.file_dock)
        self.class_dock.setFeatures(QDockWidget.DockWidgetFloatable)
        self.file_dock.setFeatures(QDockWidget.DockWidgetFloatable)

        self.dock_features = QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetFloatable
        self.dock.setFeatures(self.dock.features() ^ self.dock_features)

        # Actions
        action = partial(new_action, self)
        quit = action(get_str('quit'), self.close,
                      'Ctrl+Q', 'quit', get_str('quitApp'))

        open = action(get_str('openFile'), self.open_file,
                      'Ctrl+O', 'open', get_str('openFileDetail'))

        open_dir = action(get_str('openDir'), self.open_dir_dialog,
                          'Ctrl+u', 'open', get_str('openDir'))

        change_save_dir = action(get_str('changeSaveDir'), self.change_save_dir_dialog,
                                 'Ctrl+r', 'open', get_str('changeSavedAnnotationDir'))

        open_annotation = action(get_str('openAnnotation'), self.open_annotation_dialog,
                                 'Ctrl+Shift+O', 'open', get_str('openAnnotationDetail'))
        copy_prev_bounding = action(get_str('copyPrevBounding'), self.copy_previous_bounding_boxes, 'Ctrl+v', 'copy', get_str('copyPrevBounding'))

        open_next_image = action(get_str('nextImg'), self.open_next_image,
                                 'd', 'next', get_str('nextImgDetail'))

        open_prev_image = action(get_str('prevImg'), self.open_prev_image,
                                 'a', 'prev', get_str('prevImgDetail'))

        save = action(get_str('save'), self.save_file,
                      'Ctrl+S', 'save', get_str('saveDetail'), enabled=False)

        def get_format_meta(format):
            """
            returns a tuple containing (title, icon_name) of the selected format
            """
            if format == LabelFileFormat.PASCAL_VOC:
                return '&PascalVOC', 'format_voc'
            elif format == LabelFileFormat.YOLO:
                return '&YOLO', 'format_yolo'
            elif format == LabelFileFormat.CREATE_ML:
                return '&CreateML', 'format_createml'

        save_format = action(get_format_meta(self.label_file_format)[0],
                             self.change_format, 'Ctrl+',
                             get_format_meta(self.label_file_format)[1],
                             get_str('changeSaveFormat'), enabled=True)

        save_as = action(get_str('saveAs'), self.save_file_as,
                         'Ctrl+Shift+S', 'save-as', get_str('saveAsDetail'), enabled=False)

        close = action(get_str('closeCur'), self.close_file, 'Ctrl+W', 'close', get_str('closeCurDetail'))

        delete_image = action(
            get_str('deleteImg'), self.delete_image, 'Ctrl+Shift+D', 'close',
            get_str('deleteImgDetail'), enabled=False)

        reset_all = action(get_str('resetAll'), self.reset_all, None, 'resetall', get_str('resetAllDetail'))

        color1 = action(get_str('boxLineColor'), self.choose_color1,
                        'Ctrl+L', 'color_line', get_str('boxLineColorDetail'))

        create_mode = action(get_str('crtBox'), self.set_create_mode,
                             'w', 'new', get_str('crtBoxDetail'), enabled=False)
        edit_mode = action(get_str('editBox'), self.set_edit_mode,
                           'Ctrl+J', 'edit', get_str('editBoxDetail'), enabled=False)

        create = action(get_str('crtBox'), self.create_shape,
                        'w', 'new', get_str('crtBoxDetail'), enabled=False)
        delete = action(get_str('delBox'), self.delete_selected_shape,
                        'Delete', 'delete', get_str('delBoxDetail'), enabled=False)
        copy = action(get_str('dupBox'), self.copy_selected_shape,
                      'Ctrl+D', 'copy', get_str('dupBoxDetail'),
                      enabled=False)

        advanced_mode = action(get_str('advancedMode'), self.toggle_advanced_mode,
                               'Ctrl+Shift+A', 'expert', get_str('advancedModeDetail'),
                               checkable=True)

        hide_all = action(get_str('hideAllBox'), partial(self.toggle_polygons, False),
                          'Ctrl+H', 'hide', get_str('hideAllBoxDetail'),
                          enabled=False)
        show_all = action(get_str('showAllBox'), partial(self.toggle_polygons, True),
                          'Ctrl+A', 'hide', get_str('showAllBoxDetail'),
                          enabled=False)

        help_default = action(get_str('tutorialDefault'), self.show_default_tutorial_dialog, None, 'help', get_str('tutorialDetail'))
        show_info = action(get_str('info'), self.show_info_dialog, None, 'help', get_str('info'))
        show_shortcut = action(get_str('shortcut'), self.show_shortcuts_dialog, None, 'help', get_str('shortcut'))
        dataset_analysis = action(
            u'Dataset Analysis', self.show_dataset_analysis_page,
            'Ctrl+Shift+I', 'labels',
            u'Analyze the loaded YOLO detection dataset')

        auto_annotate = action(
            u'Auto Annotate', self.show_auto_annotate_dialog,
            'Ctrl+Shift+Z', 'ai-annotate.svg',
            u'Configure AI annotation; click again while running to cancel')

        zoom = QWidgetAction(self)
        zoom.setDefaultWidget(self.zoom_widget)
        self.zoom_widget.setWhatsThis(
            u"Zoom in or out of the image. Also accessible with"
            " %s and %s from the canvas." % (format_shortcut("Ctrl+[-+]"),
                                             format_shortcut("Ctrl+Wheel")))
        self.zoom_widget.setEnabled(False)

        zoom_in = action(get_str('zoomin'), partial(self.add_zoom, 10),
                         'Ctrl++', 'zoom-in', get_str('zoominDetail'), enabled=False)
        zoom_out = action(get_str('zoomout'), partial(self.add_zoom, -10),
                          'Ctrl+-', 'zoom-out', get_str('zoomoutDetail'), enabled=False)
        zoom_org = action(get_str('originalsize'), partial(self.set_zoom, 100),
                          'Ctrl+=', 'zoom', get_str('originalsizeDetail'), enabled=False)
        fit_window = action(get_str('fitWin'), self.set_fit_window,
                            'Ctrl+F', 'fit-window', get_str('fitWinDetail'),
                            checkable=True, enabled=False)
        fit_width = action(get_str('fitWidth'), self.set_fit_width,
                           'Ctrl+Shift+F', 'fit-width', get_str('fitWidthDetail'),
                           checkable=True, enabled=False)
        # Group zoom controls into a list for easier toggling.
        zoom_actions = (self.zoom_widget, zoom_in, zoom_out,
                        zoom_org, fit_window, fit_width)
        self.zoom_mode = self.MANUAL_ZOOM
        self.scalers = {
            self.FIT_WINDOW: self.scale_fit_window,
            self.FIT_WIDTH: self.scale_fit_width,
            # Set to one to scale to 100% when loading files.
            self.MANUAL_ZOOM: lambda: 1,
        }

        edit = action(get_str('editLabel'), self.edit_label,
                      'Ctrl+E', 'edit', get_str('editLabelDetail'),
                      enabled=False)
        self.edit_button.setDefaultAction(edit)

        no_object = action(
            u'No Object (Space)', self.mark_no_object, 'Space', 'verify',
            u'Mark this image as a confirmed negative and create an empty '
            u'YOLO label. Shortcut: Space', checkable=True, enabled=False)
        shape_line_color = action(get_str('shapeLineColor'), self.choose_shape_line_color,
                                  icon='color_line', tip=get_str('shapeLineColorDetail'),
                                  enabled=False)
        shape_fill_color = action(get_str('shapeFillColor'), self.choose_shape_fill_color,
                                  icon='color', tip=get_str('shapeFillColorDetail'),
                                  enabled=False)

        labels = self.dock.toggleViewAction()
        labels.setText(get_str('showHide'))
        labels.setShortcut('Ctrl+Shift+L')

        # Label list context menu.
        label_menu = QMenu()
        add_actions(label_menu, (edit, delete))
        self.label_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.label_list.customContextMenuRequested.connect(
            self.pop_label_list_menu)

        # Draw squares/rectangles
        self.draw_squares_option = QAction(get_str('drawSquares'), self)
        self.draw_squares_option.setShortcut('Ctrl+Shift+R')
        self.draw_squares_option.setCheckable(True)
        self.draw_squares_option.setChecked(settings.get(SETTING_DRAW_SQUARE, False))
        self.draw_squares_option.triggered.connect(self.toggle_draw_square)

        # Store actions for further handling.
        self.actions = Struct(save=save, save_format=save_format, saveAs=save_as,
                              open=open, openDir=open_dir,
                              changeSaveDir=change_save_dir,
                              close=close, resetAll=reset_all, deleteImg=delete_image,
                              lineColor=color1, create=create, delete=delete, edit=edit, copy=copy,
                              noObject=no_object,
                              openNext=open_next_image, openPrev=open_prev_image,
                              datasetAnalysis=dataset_analysis,
                              autoAnnotate=auto_annotate,
                              createMode=create_mode, editMode=edit_mode, advancedMode=advanced_mode,
                              shapeLineColor=shape_line_color, shapeFillColor=shape_fill_color,
                              zoom=zoom, zoomIn=zoom_in, zoomOut=zoom_out, zoomOrg=zoom_org,
                              fitWindow=fit_window, fitWidth=fit_width,
                              zoomActions=zoom_actions,
                              fileMenuActions=(
                                  open, open_dir, save, save_as, close, reset_all, quit),
                              beginner=(), advanced=(),
                              editMenu=(edit, copy, delete,
                                        None, color1, self.draw_squares_option),
                              beginnerContext=(create, edit, copy, delete),
                              advancedContext=(create_mode, edit_mode, edit, copy,
                                               delete, shape_line_color, shape_fill_color),
                              onLoadActive=(
                                  close, delete_image, create,
                                  create_mode, edit_mode),
                              onShapesPresent=(save_as, hide_all, show_all))
        self.update_annotation_status()

        self.menus = Struct(
            file=self.menu(get_str('menu_file')),
            edit=self.menu(get_str('menu_edit')),
            view=self.menu(get_str('menu_view')),
            analysis=self.menu(u'Analysis'),
            help=self.menu(get_str('menu_help')),
            recentFiles=QMenu(get_str('menu_openRecent')),
            labelList=label_menu)

        # Auto saving : Enable auto saving if pressing next
        self.auto_saving = QAction(get_str('autoSaveMode'), self)
        self.auto_saving.setCheckable(True)
        self.auto_saving.setChecked(settings.get(SETTING_AUTO_SAVE, False))
        # Sync single class mode from PR#106
        self.single_class_mode = QAction(get_str('singleClsMode'), self)
        self.single_class_mode.setShortcut("Ctrl+Shift+S")
        self.single_class_mode.setCheckable(True)
        self.single_class_mode.setChecked(settings.get(SETTING_SINGLE_CLASS, False))
        self.lastLabel = None
        # Add option to enable/disable labels being displayed at the top of bounding boxes
        self.display_label_option = QAction(get_str('displayLabel'), self)
        self.display_label_option.setShortcut("Ctrl+Shift+P")
        self.display_label_option.setCheckable(True)
        self.display_label_option.setChecked(settings.get(SETTING_PAINT_LABEL, False))
        self.display_label_option.triggered.connect(self.toggle_paint_labels_option)

        add_actions(self.menus.file,
                    (open, open_dir, change_save_dir, open_annotation, copy_prev_bounding, self.menus.recentFiles, save, save_format, save_as, close, reset_all, delete_image, quit))
        add_actions(self.menus.analysis, (dataset_analysis,))
        add_actions(self.menus.help, (help_default, show_info, show_shortcut))
        add_actions(self.menus.view, (
            self.auto_saving,
            self.single_class_mode,
            self.display_label_option,
            labels, advanced_mode, None,
            hide_all, show_all, None,
            zoom_in, zoom_out, zoom_org, None,
            fit_window, fit_width))

        self.menus.file.aboutToShow.connect(self.update_file_menu)

        # Custom context menu for the canvas widget:
        add_actions(self.canvas.menus[0], self.actions.beginnerContext)
        add_actions(self.canvas.menus[1], (
            action('&Copy here', self.copy_shape),
            action('&Move here', self.move_shape)))

        self.tools = self.toolbar('Tools')
        self.actions.beginner = (
            open, open_dir, change_save_dir, open_next_image, open_prev_image,
            no_object, save, save_format, None,
            create, copy, delete, delete_image, None,
            zoom_in, zoom, zoom_out, fit_window, fit_width, None,
            auto_annotate)

        self.actions.advanced = (
            open, open_dir, change_save_dir, open_next_image, open_prev_image,
            no_object, save, save_format, None,
            create_mode, edit_mode, delete_image, None,
            hide_all, show_all, None,
            auto_annotate)

        self.statusBar().showMessage('%s started.' % __appname__)
        self.statusBar().show()

        # Application state.
        self.image = QImage()
        self.file_path = ustr(default_filename)
        self.last_open_dir = None
        self.recent_files = []
        self.max_recent = 7
        self.line_color = None
        self.fill_color = None
        self.zoom_level = 100
        self.fit_window = False
        # Add Chris
        self.difficult = False

        # Fix the compatible issue for qt4 and qt5. Convert the QStringList to python list
        if settings.get(SETTING_RECENT_FILES):
            if have_qstring():
                recent_file_qstring_list = settings.get(SETTING_RECENT_FILES)
                self.recent_files = [ustr(i) for i in recent_file_qstring_list]
            else:
                self.recent_files = recent_file_qstring_list = settings.get(SETTING_RECENT_FILES)

        size = settings.get(SETTING_WIN_SIZE, QSize(600, 500))
        position = QPoint(0, 0)
        saved_position = settings.get(SETTING_WIN_POSE, position)
        # Fix the multiple monitors issue
        for i in range(QApplication.desktop().screenCount()):
            if QApplication.desktop().availableGeometry(i).contains(saved_position):
                position = saved_position
                break
        self.resize(size)
        self.move(position)
        save_dir = ustr(settings.get(SETTING_SAVE_DIR, None))
        self.last_open_dir = ustr(settings.get(SETTING_LAST_OPEN_DIR, None))
        if self.default_save_dir is None and save_dir is not None and os.path.exists(save_dir):
            self.default_save_dir = save_dir
            self.statusBar().showMessage('%s started. Annotation will be saved to %s' %
                                         (__appname__, self.default_save_dir))
            self.statusBar().show()

        self.restoreState(settings.get(SETTING_WIN_STATE, QByteArray()))
        # Older saved layouts do not know the Classes Manage dock and may put
        # it below File List. Re-establish the semantic top-to-bottom order.
        self.addDockWidget(Qt.RightDockWidgetArea, self.class_dock)
        self.splitDockWidget(self.class_dock, self.dock, Qt.Vertical)
        self.splitDockWidget(self.dock, self.file_dock, Qt.Vertical)
        self.resizeDocks(
            [self.class_dock, self.dock, self.file_dock],
            [220, 360, 300], Qt.Vertical)
        Shape.line_color = self.line_color = QColor(settings.get(SETTING_LINE_COLOR, DEFAULT_LINE_COLOR))
        Shape.fill_color = self.fill_color = QColor(settings.get(SETTING_FILL_COLOR, DEFAULT_FILL_COLOR))
        self.canvas.set_drawing_color(self.line_color)
        # Add chris
        Shape.difficult = self.difficult

        def xbool(x):
            if isinstance(x, QVariant):
                return x.toBool()
            return bool(x)

        if xbool(settings.get(SETTING_ADVANCE_MODE, False)):
            self.actions.advancedMode.setChecked(True)
            self.toggle_advanced_mode()

        # Populate the File menu dynamically.
        self.update_file_menu()

        # Since loading the file may take some time, make sure it runs in the background.
        if self.file_path and os.path.isdir(self.file_path):
            self.queue_event(partial(self.import_dir_images, self.file_path or ""))
        elif self.file_path:
            self.queue_event(partial(self.load_file, self.file_path or ""))

        # Callbacks:
        self.zoom_widget.valueChanged.connect(self.paint_canvas)

        self.populate_mode_actions()

        # Display cursor coordinates at the right of status bar
        self.label_coordinates = QLabel('')
        self.statusBar().addPermanentWidget(self.label_coordinates)

        # Open Dir if default file
        if self.file_path and os.path.isdir(self.file_path):
            self.open_dir_dialog(dir_path=self.file_path, silent=True)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Control:
            self.canvas.set_drawing_shape_to_square(False)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Control:
            # Draw rectangle if Ctrl is pressed
            self.canvas.set_drawing_shape_to_square(True)

    # Support Functions #
    def set_format(self, save_format):
        old_format = self.label_file_format
        if save_format == FORMAT_PASCALVOC:
            self.actions.save_format.setText(FORMAT_PASCALVOC)
            self.actions.save_format.setIcon(new_icon("format_voc"))
            self.label_file_format = LabelFileFormat.PASCAL_VOC
            LabelFile.suffix = XML_EXT

        elif save_format == FORMAT_YOLO:
            self.actions.save_format.setText(FORMAT_YOLO)
            self.actions.save_format.setIcon(new_icon("format_yolo"))
            self.label_file_format = LabelFileFormat.YOLO
            LabelFile.suffix = TXT_EXT

        elif save_format == FORMAT_CREATEML:
            self.actions.save_format.setText(FORMAT_CREATEML)
            self.actions.save_format.setIcon(new_icon("format_createml"))
            self.label_file_format = LabelFileFormat.CREATE_ML
            LabelFile.suffix = JSON_EXT

        if hasattr(self, 'actions'):
            self.update_annotation_status()
        if old_format != self.label_file_format and hasattr(self, 'file_list_widget'):
            self.refresh_file_list_annotations()

    def change_format(self):
        if self.auto_annotate_job_running():
            self.set_auto_annotate_status(
                u'Cancel AI annotation before changing the label format.',
                'warning')
            return
        if self.label_file_format == LabelFileFormat.PASCAL_VOC:
            self.set_format(FORMAT_YOLO)
        elif self.label_file_format == LabelFileFormat.YOLO:
            self.set_format(FORMAT_CREATEML)
        elif self.label_file_format == LabelFileFormat.CREATE_ML:
            self.set_format(FORMAT_PASCALVOC)
        else:
            raise ValueError('Unknown label file format.')
        self.set_dirty()

    def no_shapes(self):
        return not self.items_to_shapes

    def toggle_advanced_mode(self, value=True):
        self._beginner = not value
        self.canvas.set_editing(True)
        self.populate_mode_actions()
        self.edit_button.setVisible(not value)
        if value:
            self.actions.createMode.setEnabled(True)
            self.actions.editMode.setEnabled(False)
            self.dock.setFeatures(self.dock.features() | self.dock_features)
        else:
            self.dock.setFeatures(self.dock.features() ^ self.dock_features)

    def populate_mode_actions(self):
        if self.beginner():
            tool, menu = self.actions.beginner, self.actions.beginnerContext
        else:
            tool, menu = self.actions.advanced, self.actions.advancedContext
        self.tools.clear()
        add_actions(self.tools, tool)
        self.canvas.menus[0].clear()
        add_actions(self.canvas.menus[0], menu)
        self.menus.edit.clear()
        actions = (self.actions.create,) if self.beginner()\
            else (self.actions.createMode, self.actions.editMode)
        add_actions(self.menus.edit, actions + self.actions.editMenu)

    def set_beginner(self):
        self.tools.clear()
        add_actions(self.tools, self.actions.beginner)

    def set_advanced(self):
        self.tools.clear()
        add_actions(self.tools, self.actions.advanced)

    def set_dirty(self):
        self.dirty = True
        self.actions.save.setEnabled(True)

    def set_clean(self):
        self.dirty = False
        self.actions.save.setEnabled(False)
        self.actions.create.setEnabled(True)

    def toggle_actions(self, value=True):
        """Enable/Disable widgets which depend on an opened image."""
        for z in self.actions.zoomActions:
            z.setEnabled(value)
        for action in self.actions.onLoadActive:
            action.setEnabled(value)

    def queue_event(self, function):
        QTimer.singleShot(0, function)

    def status(self, message, delay=5000):
        self.statusBar().showMessage(message, delay)

    def annotation_suffix(self):
        if self.label_file_format == LabelFileFormat.PASCAL_VOC:
            return XML_EXT
        if self.label_file_format == LabelFileFormat.YOLO:
            return TXT_EXT
        if self.label_file_format == LabelFileFormat.CREATE_ML:
            return JSON_EXT
        raise ValueError('Unknown label file format.')

    def annotation_path_for_image(self, image_path):
        if not image_path:
            return None
        output_dir = self.default_save_dir
        if output_dir is None or not len(ustr(output_dir)):
            output_dir = os.path.dirname(image_path)
        image_name = os.path.basename(image_path)
        return os.path.join(
            ustr(output_dir), os.path.splitext(image_name)[0] + self.annotation_suffix())

    def yolo_annotation_path(self):
        if self.label_file_format != LabelFileFormat.YOLO:
            return None
        return self.annotation_path_for_image(self.file_path)

    def yolo_label_directory(self):
        if self.default_save_dir is not None and len(ustr(self.default_save_dir)):
            return ustr(self.default_save_dir)
        file_path = getattr(self, 'file_path', None)
        if file_path:
            return os.path.dirname(ustr(file_path))
        return None

    def sync_yolo_classes_for_auto_annotate(self):
        """Load the authoritative class-ID order before writing AI labels."""
        label_dir = self.yolo_label_directory()
        if not label_dir:
            return True
        classes_path = os.path.join(label_dir, 'classes.txt')
        if os.path.isfile(classes_path):
            try:
                with codecs.open(
                        classes_path, 'r', encoding='utf-8-sig') as stream:
                    self.label_hist[:] = [
                        line.rstrip('\r\n') for line in stream
                    ]
            except (OSError, UnicodeError) as error:
                self.set_auto_annotate_status(
                    u'Cannot read classes.txt safely: {}'.format(error),
                    'error')
                return False
            return True

        # Non-empty YOLO rows without classes.txt have no recoverable mapping
        # from numeric IDs to names. Refuse to invent a new mapping and
        # silently reinterpret the existing dataset.
        if os.path.isdir(label_dir):
            try:
                label_paths = [
                    os.path.join(label_dir, name)
                    for name in os.listdir(label_dir)
                    if name.lower().endswith('.txt') and
                    name.lower() != 'classes.txt'
                ]
                has_mapped_rows = any(
                    os.path.getsize(path) > 0 for path in label_paths)
            except OSError as error:
                self.set_auto_annotate_status(
                    u'Cannot inspect the label directory safely: {}'.format(
                        error), 'error')
                return False
            if has_mapped_rows:
                self.set_auto_annotate_status(
                    u'Auto annotate stopped: existing YOLO labels have no '
                    u'classes.txt, so class IDs cannot be preserved.',
                    'error')
                return False
        return True

    def show_dataset_analysis_page(self, _value=False):
        if self.auto_annotate_job_running():
            self.set_auto_annotate_status(
                u'Cancel AI annotation before opening Dataset Analysis.',
                'warning')
            return
        if self.dirty:
            QMessageBox.information(
                self, u'Dataset Analysis',
                u'Save the current annotation before analysis so the report '
                u'matches the label files on disk.')
            return

        if not self.analysis_mode:
            self._analysis_ui_state = {
                self.tools: self.tools.isVisible(),
                self.class_dock: self.class_dock.isVisible(),
                self.dock: self.dock.isVisible(),
                self.file_dock: self.file_dock.isVisible(),
                self.auto_annotate_bar: self.auto_annotate_bar.isVisible(),
            }
        self.analysis_mode = True
        for widget in (self.tools, self.class_dock, self.dock, self.file_dock,
                       self.auto_annotate_bar):
            widget.hide()
        self.central_stack.setCurrentWidget(self.analysis_page)
        self.update_auto_annotate_controls()

        if self.label_file_format != LabelFileFormat.YOLO:
            self.analysis_page.set_context([], None, [], auto_start=False)
            self.analysis_page.status_label.setText(
                u'This first analysis version supports YOLO detection labels only.')
            return

        label_dir = (ustr(self.default_save_dir)
                     if self.default_save_dir is not None and
                     len(ustr(self.default_save_dir)) else None)
        class_names = list(self.label_hist)
        classes_directory = label_dir
        if classes_directory is None and self.file_path:
            classes_directory = os.path.dirname(ustr(self.file_path))
        classes_path = os.path.join(classes_directory, 'classes.txt') \
            if classes_directory else None
        if classes_path and os.path.isfile(classes_path):
            try:
                with codecs.open(
                        classes_path, 'r', encoding='utf-8-sig') as stream:
                    class_names = [line.rstrip('\r\n') for line in stream]
            except (OSError, UnicodeError):
                pass
        image_paths = list(self.m_img_list)
        if not image_paths and self.file_path:
            image_paths = [self.file_path]
        self.analysis_page.set_context(
            image_paths, label_dir, class_names, auto_start=True)

    def show_annotation_page(self):
        self.analysis_mode = False
        self.central_stack.setCurrentWidget(self.scroll_area)
        if self._analysis_ui_state is not None:
            for widget, visible in self._analysis_ui_state.items():
                widget.setVisible(visible)
        self._analysis_ui_state = None
        self.update_auto_annotate_controls()
        self.canvas.setFocus(Qt.OtherFocusReason)

    def refresh_yolo_class_panel(self):
        if (hasattr(self, 'class_manager_panel') and
                self.label_file_format == LabelFileFormat.YOLO):
            self.class_manager_panel.set_context(
                self.yolo_label_directory(), True, force=True)

    def yolo_classes_changed(self, backup_dir):
        label_dir = self.yolo_label_directory()
        manager = YoloClassManager(label_dir)
        self.label_hist[:] = manager.classes
        current_file = self.file_path
        self.refresh_file_list_annotations()
        if current_file and os.path.isfile(current_file):
            self.load_file(current_file)
        self.status(
            u'YOLO classes updated; backup created in {}'.format(backup_dir),
            10000)

    # ------------------------------------------------------------------
    # Auto annotate (zero-shot detection with manual approval)
    # ------------------------------------------------------------------

    def auto_annotate_job_running(self):
        thread = self.auto_annotate_thread
        return bool(
            self.auto_annotate_running or
            (thread is not None and thread.isRunning()))

    def set_auto_annotate_status(self, text, state='neutral'):
        """Show one concise, single-language AI status in the status bar."""
        message = u' '.join(ustr(text).split())
        if state == 'neutral':
            self.statusBar().showMessage(message)
        else:
            self.status(message, 12000)

    def update_auto_annotate_controls(self):
        """Render configuration, worker, and review state independently."""
        running = self.auto_annotate_job_running()
        has_image = bool(getattr(self, 'file_path', None))
        is_yolo = self.label_file_format == LabelFileFormat.YOLO
        idle_annotation_page = not running and not self.analysis_mode

        if hasattr(self, 'auto_run_button'):
            self.auto_run_button.setEnabled(
                self.auto_annotate_configured and has_image and is_yolo and
                idle_annotation_page and not self.auto_review_pending)
            self.auto_approve_next_button.setEnabled(
                self.auto_review_pending and has_image and is_yolo and
                idle_annotation_page)
            self.auto_clear_ai_button.setEnabled(
                self.auto_review_pending and has_image and is_yolo and
                idle_annotation_page)
            if self.auto_review_pending:
                self.auto_run_button.setToolTip(
                    u'Approve the current AI Pending image before rerunning')
            elif not self.auto_annotate_configured:
                self.auto_run_button.setToolTip(
                    u'Configure Auto Annotate from the left toolbar first')
            else:
                self.auto_run_button.setToolTip(
                    u'Annotate the current image and save it as AI Pending '
                    u'for review')

        actions = getattr(self, 'actions', None)
        action = getattr(actions, 'autoAnnotate', None)
        if action is not None:
            icon_name = (
                'ai-annotate-active.svg'
                if self.auto_annotate_configured
                else 'ai-annotate.svg')
            action.setIcon(new_icon(icon_name))
            action.setEnabled(
                not self.analysis_mode and
                not self.auto_annotate_cancel_requested)
            if running:
                tip = (
                    u'Cancellation requested; waiting for inference'
                    if self.auto_annotate_cancel_requested else
                    u'Cancel the running AI annotation task')
            elif self.auto_annotate_configured:
                tip = u'Edit or disable the active AI annotation configuration'
            else:
                tip = u'Configure AI annotation'
            action.setToolTip(tip)
            action.setStatusTip(tip)

    def apply_auto_annotate_config(self, params):
        mode = ustr(params.get('mode', MODE_ZERO_SHOT))
        if mode not in (MODE_ZERO_SHOT, MODE_CUSTOM_YOLO):
            mode = MODE_ZERO_SHOT
        device = ustr(params.get('device', u'cpu')).strip().lower()
        if device not in (u'cpu', u'cuda'):
            device = u'cpu'
        if mode == MODE_CUSTOM_YOLO:
            raw_classes = params.get('classes', [])
            if isinstance(raw_classes, str):
                raw_classes = [raw_classes]
            clean_classes = [
                ustr(class_name).strip() for class_name in raw_classes
                if ustr(class_name).strip()
            ]
            custom_model_path = os.path.abspath(ustr(
                params.get('custom_model_path', u'')).strip())
            if (not os.path.isfile(custom_model_path) or
                    os.path.splitext(custom_model_path)[1].lower() != '.pt'):
                self.set_auto_annotate_status(
                    u'Choose a valid trusted local YOLO .pt model.',
                    'warning')
                return False
        else:
            clean_classes, _prompts = parse_classes(
                params.get('classes', []))
            custom_model_path = ustr(
                params.get('custom_model_path', u'')).strip()
        if not clean_classes:
            return False
        if len({class_name.lower() for class_name in clean_classes}) != \
                len(clean_classes):
            self.set_auto_annotate_status(
                u'Model class names must be unique.', 'warning')
            return False
        model = ustr(params.get('model', u'tiny'))
        if model not in ZERO_SHOT_MODELS:
            model = u'tiny'
        self.auto_annotate_params = {
            'mode': mode,
            'device': device,
            'classes': clean_classes,
            'model': model,
            'box_threshold': float(params.get(
                'box_threshold', DEFAULT_BOX_THRESHOLD)),
            'text_threshold': float(params.get(
                'text_threshold', DEFAULT_TEXT_THRESHOLD)),
            'custom_model_path': custom_model_path,
            'confidence_threshold': float(params.get(
                'confidence_threshold', 0.25)),
            'iou_threshold': float(params.get('iou_threshold', 0.70)),
        }
        self.auto_annotate_configured = True
        self.update_auto_annotate_controls()
        self.set_auto_annotate_status(
            (u'Custom YOLO annotation configured.'
             if mode == MODE_CUSTOM_YOLO else
             u'Zero-shot annotation configured.'), 'success')
        return True

    def disable_auto_annotate_config(self):
        self.auto_annotate_configured = False
        self.update_auto_annotate_controls()
        self.set_auto_annotate_status(
            u'Auto annotate disabled.', 'success')

    def show_auto_annotate_dialog(self, _value=False):
        """Configure AI annotation, or cancel the active worker."""
        if self.auto_annotate_job_running():
            self.cancel_auto_annotate()
            return
        self.auto_annotate_dialog.prepare(
            self.auto_annotate_params,
            self.auto_annotate_configured,
            self.label_hist)
        batch_available = bool(
            self.m_img_list and
            self.label_file_format == LabelFileFormat.YOLO and
            not self.dirty)
        self.auto_annotate_dialog.batch_button.setEnabled(batch_available)
        if self.dirty:
            batch_tip = u'Save or discard current edits before batch annotation'
        elif self.label_file_format != LabelFileFormat.YOLO:
            batch_tip = u'Batch annotation currently supports YOLO only'
        elif not self.m_img_list:
            batch_tip = u'Open an image directory before batch annotation'
        else:
            batch_tip = (
                u'Apply these settings and annotate every unlabeled image. '
                u'Existing annotations are not overwritten')
        self.auto_annotate_dialog.batch_button.setToolTip(batch_tip)
        result = self.auto_annotate_dialog.exec_()
        if result == QDialog.Accepted:
            self.apply_auto_annotate_config(
                self.auto_annotate_dialog.get_params())
        elif result == self.auto_annotate_dialog.BATCH_RESULT:
            if self.apply_auto_annotate_config(
                    self.auto_annotate_dialog.get_params()):
                self.run_configured_batch_auto_annotate()
        elif result == self.auto_annotate_dialog.DISABLE_RESULT:
            self.disable_auto_annotate_config()

    def run_configured_auto_annotate(self):
        if not self.auto_annotate_configured:
            self.show_auto_annotate_dialog()
            return
        self.run_auto_annotate(dict(self.auto_annotate_params))

    def run_configured_batch_auto_annotate(self):
        if not self.auto_annotate_configured:
            self.show_auto_annotate_dialog()
            return
        self.run_batch_auto_annotate(dict(self.auto_annotate_params))

    def run_auto_annotate(self, params):
        if self.analysis_mode:
            return
        if not self.file_path:
            self.set_auto_annotate_status(
                u'Open an image first.', 'warning')
            return
        if self.label_file_format != LabelFileFormat.YOLO:
            self.set_auto_annotate_status(
                u'AI annotation currently supports YOLO only.', 'warning')
            return
        if self.auto_review_pending:
            self.set_auto_annotate_status(
                u'Approve the current AI Pending image before rerunning.',
                'warning')
            return
        if (self.auto_annotate_thread is not None and
                self.auto_annotate_thread.isRunning()):
            return
        if not params.get('classes'):
            self.set_auto_annotate_status(
                (u'The custom YOLO model has no readable classes.'
                 if params.get('mode') == MODE_CUSTOM_YOLO else
                 u'Enter at least one class to detect.'), 'warning')
            return
        if not self.sync_yolo_classes_for_auto_annotate():
            return
        # Legacy overlay proposals are cleared; AI detections now become
        # ordinary editable shapes immediately.
        self.clear_auto_annotations()
        self._auto_annotate_target_path = self.file_path
        self._auto_annotate_backend = params.get('mode', MODE_ZERO_SHOT)
        self.auto_annotate_running = True
        self.auto_annotate_cancel_requested = False
        self.auto_annotate_terminal_received = False
        self.update_auto_annotate_controls()
        self.set_auto_annotate_status(u'Starting detection…')
        self.auto_annotate_thread = QThread(self)
        self.auto_annotate_worker = AutoAnnotateWorker(
            self.file_path, params['classes'],
            box_threshold=params['box_threshold'],
            text_threshold=params['text_threshold'],
            model=params['model'],
            mode=params.get('mode', MODE_ZERO_SHOT),
            custom_model_path=params.get('custom_model_path', u''),
            confidence_threshold=params.get('confidence_threshold', 0.25),
            iou_threshold=params.get('iou_threshold', 0.70),
            device=params.get('device', u'cpu'))
        self.auto_annotate_worker.moveToThread(self.auto_annotate_thread)
        self.auto_annotate_thread.started.connect(
            self.auto_annotate_worker.run)
        self.auto_annotate_worker.status.connect(
            self.set_auto_annotate_status)
        self.auto_annotate_worker.finished.connect(
            self._auto_annotate_finished)
        self.auto_annotate_worker.failed.connect(self._auto_annotate_failed)
        self.auto_annotate_worker.cancelled.connect(
            self._auto_annotate_cancelled)
        for terminal_signal in (self.auto_annotate_worker.finished,
                                self.auto_annotate_worker.failed,
                                self.auto_annotate_worker.cancelled):
            terminal_signal.connect(self.auto_annotate_worker.deleteLater)
            terminal_signal.connect(self.auto_annotate_thread.quit)
        self.auto_annotate_thread.finished.connect(
            self._auto_annotate_thread_finished)
        self.set_batch_annotation_ui_locked(True)
        self.auto_annotate_thread.start()

    def run_batch_auto_annotate(self, params):
        """Run zero-shot detection for every currently unannotated image."""
        if self.analysis_mode:
            return
        if self.label_file_format != LabelFileFormat.YOLO:
            self.set_auto_annotate_status(
                u'Batch annotation currently supports YOLO only.', 'warning')
            return
        if (self.auto_annotate_thread is not None and
                self.auto_annotate_thread.isRunning()):
            return
        if self.dirty:
            self.set_auto_annotate_status(
                u'Save or discard current edits before starting a batch.',
                'warning')
            return
        if not params.get('classes'):
            self.set_auto_annotate_status(
                u'Enter at least one class to detect.', 'warning')
            return

        tasks = []
        annotation_paths = set()
        duplicate_paths = set()
        for image_path in self.m_img_list:
            if self.annotation_state_for_image(image_path) != \
                    FILE_STATE_UNANNOTATED:
                continue
            annotation_path = self.annotation_path_for_image(image_path)
            normalized_path = os.path.normcase(os.path.abspath(
                annotation_path))
            if normalized_path in annotation_paths:
                duplicate_paths.add(annotation_path)
                continue
            annotation_paths.add(normalized_path)
            tasks.append({
                'image_path': image_path,
                'annotation_path': annotation_path,
            })

        if duplicate_paths:
            self.set_auto_annotate_status(
                u'Batch stopped: duplicate image basenames would overwrite '
                u'the same label file.', 'error')
            return
        if not tasks:
            self.set_auto_annotate_status(
                u'No unannotated images to process.', 'warning')
            return

        label_dirs = {
            os.path.dirname(os.path.abspath(task['annotation_path']))
            for task in tasks
        }
        if len(label_dirs) != 1:
            self.set_auto_annotate_status(
                u'Batch stopped: images resolve to multiple label folders. '
                u'Choose one Save Directory first.', 'error')
            return

        if params.get('mode') == MODE_CUSTOM_YOLO:
            clean_classes = list(params['classes'])
        else:
            clean_classes, _prompts = parse_classes(params['classes'])
        label_dir = next(iter(label_dirs))
        classes_path = os.path.join(label_dir, 'classes.txt')
        if os.path.isfile(classes_path):
            try:
                with codecs.open(
                        classes_path, 'r', encoding='utf-8-sig') as stream:
                    batch_classes = [line.rstrip('\r\n') for line in stream]
            except (OSError, UnicodeError) as error:
                self.set_auto_annotate_status(
                    u'Cannot read classes.txt: {}'.format(error), 'error')
                return
        else:
            existing_labels = [
                name for name in os.listdir(label_dir)
                if name.lower().endswith('.txt') and
                name.lower() != 'classes.txt'
            ] if os.path.isdir(label_dir) else []
            if existing_labels:
                self.set_auto_annotate_status(
                    u'Batch stopped: existing YOLO labels have no '
                    u'classes.txt, so class IDs cannot be preserved.',
                    'error')
                return
            batch_classes = []
        # The Custom YOLO worker reloads the checkpoint and merges its current
        # native class names before writing the first label.  Do not seed that
        # mapping from dialog metadata here: the file may have been replaced
        # after configuration, and stale names must not leak into classes.txt.
        if params.get('mode') != MODE_CUSTOM_YOLO:
            for class_name in clean_classes:
                if class_name not in batch_classes:
                    batch_classes.append(class_name)

        answer = QMessageBox.question(
            self, u'Batch Annotate',
            u'Annotate {} unlabeled image(s)?\n'
            u'Existing annotations will not be overwritten.'.format(
                len(tasks)),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return

        batch_thread = QThread(self)
        batch_worker = None
        try:
            batch_worker = BatchAutoAnnotateWorker(
                tasks, clean_classes, class_list=batch_classes,
                box_threshold=params['box_threshold'],
                text_threshold=params['text_threshold'],
                model=params['model'],
                mode=params.get('mode', MODE_ZERO_SHOT),
                custom_model_path=params.get('custom_model_path', u''),
                confidence_threshold=params.get(
                    'confidence_threshold', 0.25),
                iou_threshold=params.get('iou_threshold', 0.70),
                device=params.get('device', u'cpu'))
            batch_worker.moveToThread(batch_thread)
        except Exception as error:
            if batch_worker is not None:
                batch_worker.deleteLater()
            batch_thread.deleteLater()
            self.set_auto_annotate_status(
                u'Could not start batch annotation: {}'.format(error),
                'error')
            return

        self.clear_auto_annotations()
        self._auto_annotate_target_path = None
        self.auto_annotate_running = True
        self.auto_annotate_cancel_requested = False
        self.auto_annotate_terminal_received = False
        self.update_auto_annotate_controls()
        self.set_auto_annotate_status(
            u'Starting batch: {} image(s)…'.format(len(tasks)))
        self.batch_auto_annotate_running = True
        self.set_batch_annotation_ui_locked(True)
        self.auto_annotate_thread = batch_thread
        self.auto_annotate_worker = batch_worker
        self.auto_annotate_thread.started.connect(
            self.auto_annotate_worker.run)
        self.auto_annotate_worker.status.connect(
            self._batch_auto_annotate_status)
        self.auto_annotate_worker.progress.connect(
            self._batch_auto_annotate_progress)
        self.auto_annotate_worker.finished.connect(
            self._batch_auto_annotate_finished)
        self.auto_annotate_worker.failed.connect(
            self._batch_auto_annotate_failed)
        self.auto_annotate_worker.cancelled.connect(
            self._batch_auto_annotate_cancelled)
        for terminal_signal in (self.auto_annotate_worker.finished,
                                self.auto_annotate_worker.failed,
                                self.auto_annotate_worker.cancelled):
            terminal_signal.connect(self.auto_annotate_worker.deleteLater)
            terminal_signal.connect(self.auto_annotate_thread.quit)
        self.auto_annotate_thread.finished.connect(
            self._auto_annotate_thread_finished)
        self.batch_progress_dialog.begin(len(tasks))
        self.auto_annotate_thread.start()

    def _batch_auto_annotate_status(self, message):
        self.set_auto_annotate_status(message)
        if self.batch_progress_dialog.running:
            dialog_message = ustr(message)
            if dialog_message.startswith(u'Batch ') and u': ' in dialog_message:
                dialog_message = dialog_message.split(u': ', 1)[1]
            elif dialog_message.startswith(u'Loading zero-shot model'):
                dialog_message = u'Loading model…'
            self.batch_progress_dialog.set_status(dialog_message)

    def _batch_auto_annotate_progress(
            self, completed, total, image_path, box_count):
        self.batch_progress_dialog.set_progress(
            completed, total, image_path, box_count)
        if box_count >= 0:
            message = u'Batch {}/{}: {} — {} box(es)'.format(
                completed, total, os.path.basename(image_path), box_count)
        else:
            message = u'Batch {}/{}: {} — failed'.format(
                completed, total, os.path.basename(image_path))
        self.set_auto_annotate_status(
            message, 'warning' if box_count < 0 else 'neutral')

    def _refresh_after_batch(self, result):
        classes = result.get('classes') if isinstance(result, dict) else None
        if classes:
            self.label_hist[:] = classes
        current_file = self.file_path
        self.refresh_file_list_annotations()
        self.refresh_yolo_class_panel()
        if current_file and os.path.isfile(current_file):
            self.load_file(current_file)

    def _batch_auto_annotate_finished(self, result):
        self._mark_auto_annotate_terminal_received()
        self._refresh_after_batch(result)
        completed = len(result.get('completed', []))
        failed = len(result.get('failed', []))
        state = 'success' if not failed else 'warning'
        self.set_auto_annotate_status(
            u'Batch complete: {} pending, {} failed.'.format(
                completed, failed), state)

    def _batch_auto_annotate_cancelled(self, result):
        self._mark_auto_annotate_terminal_received()
        self._refresh_after_batch(result)
        completed = len(result.get('completed', []))
        self.set_auto_annotate_status(
            u'Batch cancelled: {} completed.'.format(completed), 'warning')

    def _batch_auto_annotate_failed(self, message):
        self._mark_auto_annotate_terminal_received()
        self.refresh_file_list_annotations()
        self.refresh_yolo_class_panel()
        self.set_auto_annotate_status(message, 'error')

    def cancel_auto_annotate(self):
        if self.auto_annotate_terminal_received:
            return
        worker = self.auto_annotate_worker
        if worker is None:
            return
        try:
            worker.cancel()
        except RuntimeError:
            self._mark_auto_annotate_terminal_received()
            return
        self.auto_annotate_cancel_requested = True
        self.update_auto_annotate_controls()
        self.set_auto_annotate_status(
            u'Cancelling after the current inference…',
            'warning')

    def _mark_auto_annotate_terminal_received(self):
        self.auto_annotate_terminal_received = True
        if self.batch_progress_dialog.running:
            self.batch_progress_dialog.mark_finishing()

    def _auto_annotate_thread_finished(self):
        was_batch = self.batch_auto_annotate_running
        if self.auto_annotate_thread is not None:
            self.auto_annotate_thread.deleteLater()
        self.auto_annotate_worker = None
        self.auto_annotate_thread = None
        self.auto_annotate_running = False
        self.auto_annotate_cancel_requested = False
        self.auto_annotate_terminal_received = False
        self.batch_auto_annotate_running = False
        self.set_batch_annotation_ui_locked(False)
        self.update_auto_annotate_controls()
        if was_batch:
            self.batch_progress_dialog.finish()

    def set_batch_annotation_ui_locked(self, locked):
        """Prevent dataset writes while any AI inference worker is active."""
        if locked:
            if self._batch_ui_state is not None:
                return
            widgets = (
                self.canvas, self.dock, self.file_dock,
                self.class_dock)
            actions = (
                self.actions.open, self.actions.openDir,
                self.actions.changeSaveDir, self.actions.openNext,
                self.actions.openPrev, self.actions.save,
                self.actions.saveAs, self.actions.save_format,
                self.actions.close, self.actions.resetAll,
                self.actions.deleteImg, self.actions.create,
                self.actions.createMode, self.actions.editMode,
                self.actions.edit, self.actions.copy,
                self.actions.delete, self.actions.noObject,
                self.actions.shapeLineColor, self.actions.shapeFillColor,
                self.actions.datasetAnalysis)
            menus = (self.menus.file, self.menus.edit)
            self._batch_ui_state = {
                'widgets': [(widget, widget.isEnabled())
                            for widget in widgets],
                'actions': [(action, action.isEnabled())
                            for action in actions],
                'menus': [(menu, menu.isEnabled()) for menu in menus],
            }
            for widget, _enabled in self._batch_ui_state['widgets']:
                widget.setEnabled(False)
            for action, _enabled in self._batch_ui_state['actions']:
                action.setEnabled(False)
            for menu, _enabled in self._batch_ui_state['menus']:
                menu.setEnabled(False)
            return

        state = self._batch_ui_state
        self._batch_ui_state = None
        if state is None:
            return
        for widget, enabled in state['widgets']:
            widget.setEnabled(enabled)
        for action, enabled in state['actions']:
            action.setEnabled(enabled)
        for menu, enabled in state['menus']:
            menu.setEnabled(enabled)
        has_shapes = bool(self.items_to_shapes)
        self.actions.save.setEnabled(bool(self.dirty and self.file_path))
        for action in self.actions.onShapesPresent:
            action.setEnabled(has_shapes)
        selected = bool(
            self.canvas.selected_shape is not None and
            self.canvas.selected_shape in self.shapes_to_items)
        for action in (
                self.actions.edit, self.actions.copy, self.actions.delete,
                self.actions.shapeLineColor, self.actions.shapeFillColor):
            action.setEnabled(selected)
        self.update_annotation_status()

    def _auto_annotate_finished(self, detections):
        self._mark_auto_annotate_terminal_received()
        detections = list(detections)
        if self.file_path != getattr(self, '_auto_annotate_target_path', None):
            # The user moved to another image while detection was
            # running; the results no longer belong to this image.
            self.set_auto_annotate_status(
                u'Image changed; detection results discarded.', 'warning')
            return
        # Inference may take long enough for another process to update the
        # dataset. Re-read the class mapping immediately before the write.
        if not self.sync_yolo_classes_for_auto_annotate():
            return
        records = build_proposal_records(detections)
        for record in records:
            self._add_editable_auto_shape(record)
        self.set_dirty()
        if not self.save_current_as_ai_pending({
                'source': (
                    'single-custom-yolo'
                    if getattr(self, '_auto_annotate_backend',
                               MODE_ZERO_SHOT) == MODE_CUSTOM_YOLO
                    else 'single-auto-annotate'),
                'boxes': len(self.canvas.shapes),
                'detected_boxes': len(records),
        }):
            self.set_auto_annotate_status(
                u'Could not save editable AI annotations.', 'error')
            return
        if records:
            message = u'Detection complete: {} box(es). Review before approval.'.format(
                len(records))
            state = 'warning'
        else:
            message = u'No objects detected. Add missing boxes or approve.'
            state = 'warning'
        self.set_auto_annotate_status(message, state)

    def _auto_annotate_failed(self, message):
        self._mark_auto_annotate_terminal_received()
        self.set_auto_annotate_status(message, 'error')

    def _auto_annotate_cancelled(self):
        self._mark_auto_annotate_terminal_received()
        self.set_auto_annotate_status(u'Detection cancelled.', 'warning')

    def _add_editable_auto_shape(self, record):
        """Put one AI detection into the normal editable canvas model."""
        shape = record['shape']
        label = record['label']
        shape.label = label
        shape.auto_generated = True
        self.apply_shape_review_style(shape)
        self.canvas.add_shape(shape)
        self.is_negative_image = False
        self.add_label(shape)
        if label not in self.label_hist:
            self.label_hist.append(label)

    def apply_shape_review_style(self, shape):
        """Apply provenance-aware styling to an editable canvas shape."""
        if getattr(shape, 'auto_generated', False):
            shape.line_color = QColor(AI_BOX_LINE_COLOR)
            shape.fill_color = QColor(AI_BOX_FILL_COLOR)
            shape.dashed = True
        else:
            color = generate_color_by_text(shape.label)
            shape.line_color = color
            shape.fill_color = color
            shape.dashed = False

    def ai_shape_indices(self):
        """Return current YOLO row indices that originated from AI."""
        return [
            index for index, shape in enumerate(self.canvas.shapes)
            if getattr(shape, 'auto_generated', False)
        ]

    def pending_review_details(self, annotation_path, details=None):
        """Build sidecar metadata for the current pending canvas."""
        record = pending_details(annotation_path)
        if isinstance(details, dict):
            record.update(details)
        record['boxes'] = len(self.canvas.shapes)
        record['ai_shape_indices'] = self.ai_shape_indices()
        return record

    def update_pending_review_details(self, annotation_path, details=None):
        """Persist provenance without letting optional metadata crash the UI."""
        try:
            mark_pending(
                annotation_path,
                self.pending_review_details(annotation_path, details))
        except (OSError, TypeError, ValueError) as error:
            self.set_auto_annotate_status(
                u'Could not save AI box provenance: {}'.format(error),
                'error')
            return False
        return True

    def save_current_as_ai_pending(self, details=None):
        """Persist the editable canvas outside the training-ready .txt path."""
        annotation_path = self.yolo_annotation_path()
        if not annotation_path:
            return False
        pending_path = pending_annotation_path(annotation_path)
        if not self.save_labels(pending_path):
            return False
        if not self.update_pending_review_details(annotation_path, details):
            return False
        for shape in self.canvas.shapes:
            self.apply_shape_review_style(shape)
        self.is_negative_image = self.no_shapes()
        self.canvas.set_no_object_status(False)
        self.refresh_file_item_annotation(self.file_path)
        self.refresh_yolo_class_panel()
        self.update_annotation_status()
        self.set_clean()
        self.canvas.update()
        return True

    def clear_auto_annotations(self):
        """Clear overlays left by pre-post16 proposal-based sessions."""
        self.auto_proposals = []
        self.canvas.clear_proposals()

    def shutdown_auto_annotate(self):
        """Request cancellation; return whether the app may close safely."""
        if self.batch_progress_dialog.running:
            self.batch_progress_dialog.request_cancel()
            self.batch_progress_dialog.raise_()
            return False
        if (self.auto_annotate_worker is not None and
                not self.auto_annotate_terminal_received):
            try:
                self.auto_annotate_worker.cancel()
            except RuntimeError:
                self.auto_annotate_terminal_received = True
        thread = self.auto_annotate_thread
        if thread is not None and thread.isRunning():
            self.auto_annotate_cancel_requested = True
            self.update_auto_annotate_controls()
            self.set_auto_annotate_status(
                u'Waiting for inference to finish before closing.',
                'warning')
            return False
        return True


    def annotation_state_for_image(self, image_path):
        annotation_path = self.annotation_path_for_image(image_path)
        if not annotation_path:
            return FILE_STATE_UNANNOTATED
        if (self.label_file_format == LabelFileFormat.YOLO and
                is_pending(annotation_path)):
            return FILE_STATE_AI_PENDING
        if os.path.isfile(annotation_path):
            return FILE_STATE_ANNOTATED
        return FILE_STATE_UNANNOTATED

    def set_file_item_annotation(
            self, item, annotation_state, annotation_path=None):
        annotated = annotation_state == FILE_STATE_ANNOTATED
        item.setData(Qt.UserRole, bool(annotated))
        item.setData(FILE_STATE_ROLE, annotation_state)
        check_states = {
            FILE_STATE_ANNOTATED: Qt.Checked,
            FILE_STATE_AI_PENDING: Qt.PartiallyChecked,
            FILE_STATE_UNANNOTATED: Qt.Unchecked,
        }
        item.setData(
            Qt.CheckStateRole,
            check_states.get(annotation_state, Qt.Unchecked))
        item.setFlags(item.flags() & ~Qt.ItemIsUserCheckable)
        if annotation_path:
            state_names = {
                FILE_STATE_ANNOTATED: u'Annotated / 已标注',
                FILE_STATE_AI_PENDING: u'AI Pending / AI待审核',
                FILE_STATE_UNANNOTATED: u'Unannotated; expected label / 未标注',
            }
            state = state_names.get(annotation_state, annotation_state)
            item.setToolTip(u'{}: {}'.format(state, annotation_path))

    def refresh_file_item_annotation(self, image_path):
        image_path = ustr(image_path) if image_path else None
        if not image_path:
            return
        for row in range(self.file_list_widget.count()):
            item = self.file_list_widget.item(row)
            if ustr(item.text()) == image_path:
                annotation_path = self.annotation_path_for_image(image_path)
                self.set_file_item_annotation(
                    item, self.annotation_state_for_image(image_path),
                    annotation_path)
                break
        self.apply_file_filter()

    def refresh_file_list_annotations(self):
        for row in range(self.file_list_widget.count()):
            item = self.file_list_widget.item(row)
            annotation_path = self.annotation_path_for_image(ustr(item.text()))
            self.set_file_item_annotation(
                item, self.annotation_state_for_image(ustr(item.text())),
                annotation_path)
        self.apply_file_filter()

    def update_file_list_summary(self):
        filtered_indices = self.filtered_image_indices()
        filtered_total = len(filtered_indices)
        current_position = 0
        current_file = getattr(self, 'file_path', None)
        if current_file in self.m_img_list:
            current_index = self.m_img_list.index(current_file)
            if current_index in filtered_indices:
                current_position = filtered_indices.index(current_index) + 1
        filter_names = {
            u'all': u'All',
            u'annotated': u'Annotated',
            u'ai_pending': u'AI Pending',
            u'unannotated': u'Unannotated',
        }
        self.file_count_label.setText(u'{} {}/{}'.format(
            filter_names.get(self.current_file_filter(), u'All'),
            current_position, filtered_total))

    def current_file_filter(self):
        value = self.file_filter_combo.currentData()
        return ustr(value) if value is not None else u'all'

    def filtered_image_indices(self):
        file_filter = self.current_file_filter()
        indices = []
        for row in range(self.file_list_widget.count()):
            item = self.file_list_widget.item(row)
            annotation_state = item.data(FILE_STATE_ROLE)
            if annotation_state is None:
                annotation_state = (FILE_STATE_ANNOTATED
                                    if bool(item.data(Qt.UserRole))
                                    else FILE_STATE_UNANNOTATED)
            annotation_state = ustr(annotation_state)
            if ((file_filter == annotation_state) or
                    file_filter == u'all'):
                indices.append(row)
        return indices

    def apply_file_filter(self, _index=None):
        filtered_indices = set(self.filtered_image_indices())
        for row in range(self.file_list_widget.count()):
            item = self.file_list_widget.item(row)
            hidden = row not in filtered_indices
            item.setHidden(hidden)
        self.update_file_list_summary()

    def file_filter_changed(self, _index=None):
        new_filter = self.current_file_filter()
        if self.dirty and not self.may_continue():
            previous_index = self.file_filter_combo.findData(
                self.active_file_filter)
            signals_were_blocked = self.file_filter_combo.blockSignals(True)
            self.file_filter_combo.setCurrentIndex(previous_index)
            self.file_filter_combo.blockSignals(signals_were_blocked)
            return

        self.active_file_filter = new_filter
        self.apply_file_filter()
        filtered_indices = self.filtered_image_indices()
        if filtered_indices:
            self.cur_img_idx = filtered_indices[0]
            self.load_file(self.m_img_list[self.cur_img_idx])
        elif self.file_list_widget.count():
            self.reset_state()
            self.canvas.setEnabled(False)
            self.update_file_list_summary()

    def visible_image_indices(self):
        return self.filtered_image_indices()

    def set_no_object_checked(self, checked):
        action = getattr(getattr(self, 'actions', None), 'noObject', None)
        if action is None:
            return
        signals_were_blocked = action.blockSignals(True)
        try:
            action.setChecked(checked)
        finally:
            action.blockSignals(signals_were_blocked)

    def update_annotation_status(self):
        shape_count = len(self.items_to_shapes)
        has_image = bool(getattr(self, 'file_path', None))
        is_yolo = self.label_file_format == LabelFileFormat.YOLO
        annotation_path = self.annotation_path_for_image(
            self.file_path) if has_image else None
        ai_pending = bool(
            is_yolo and annotation_path and is_pending(annotation_path))

        if not has_image:
            text = u'Status: No image'
            style = u'padding: 4px; color: #616161;'
        elif ai_pending:
            if shape_count:
                text = u'Status: AI pending review — {} object(s)'.format(
                    shape_count)
            else:
                text = u'Status: AI pending review — no detections'
            style = (u'padding: 4px; font-weight: bold; color: #e65100; '
                     u'background-color: #fff3e0;')
        elif self.is_negative_image:
            text = u'Status: Confirmed no object \u2713'
            style = (u'padding: 4px; font-weight: bold; color: white; '
                     u'background-color: #2e7d32;')
        elif shape_count:
            text = u'Status: {} object(s)'.format(shape_count)
            style = (u'padding: 4px; font-weight: bold; color: #0d47a1; '
                     u'background-color: #e3f2fd;')
        else:
            text = u'Status: Unlabeled'
            style = (u'padding: 4px; font-weight: bold; color: #e65100; '
                     u'background-color: #fff3e0;')

        warning_count = getattr(self, 'yolo_warning_count', 0)
        if warning_count:
            text += u' | YOLO warning(s): {}'.format(warning_count)
            style = (u'padding: 4px; font-weight: bold; color: #7f3f00; '
                     u'background-color: #fff0b3;')

        self.annotation_status_label.setText(text)
        self.annotation_status_label.setStyleSheet(style)
        self.set_no_object_checked(self.is_negative_image and not ai_pending)
        self.canvas.set_no_object_status(
            self.is_negative_image and has_image and not ai_pending)
        self.auto_review_pending = ai_pending
        self.update_auto_annotate_controls()

        action = getattr(getattr(self, 'actions', None), 'noObject', None)
        if action is not None:
            action.setEnabled(
                has_image and is_yolo and shape_count == 0 and not ai_pending)
        if hasattr(self, 'class_manager_panel'):
            self.class_manager_panel.set_context(
                self.yolo_label_directory() if is_yolo else None,
                is_yolo)

    def confirm_ai_review(self, advance=False):
        """Persist edits and explicitly promote an AI result to reviewed."""
        if not self.file_path or self.label_file_format != LabelFileFormat.YOLO:
            return False
        annotation_path = self.yolo_annotation_path()
        if not is_pending(annotation_path):
            self.set_auto_annotate_status(
                u'This image is not awaiting AI review.', 'warning')
            return False
        if self.dirty:
            self.save_file()
            if self.dirty:
                return False
        if not mark_reviewed(annotation_path):
            self.set_auto_annotate_status(
                u'Pending label is missing; review state was not changed.',
                'error')
            return False
        for shape in self.canvas.shapes:
            shape.auto_generated = False
            self.apply_shape_review_style(shape)
        self.canvas.update()
        self.refresh_file_item_annotation(self.file_path)
        self.update_annotation_status()
        self.set_auto_annotate_status(
            u'Image confirmed as reviewed.', 'success')
        if advance:
            self.open_next_after_completion()
        return True

    def clear_current_ai_annotations(self):
        """Remove AI-origin boxes and leave the pending-review workflow."""
        if not self.file_path or self.label_file_format != LabelFileFormat.YOLO:
            return False
        annotation_path = self.yolo_annotation_path()
        if not is_pending(annotation_path):
            self.set_auto_annotate_status(
                u'This image is not awaiting AI review.', 'warning')
            return False

        retained_shapes = [
            shape for shape in self.canvas.shapes
            if not getattr(shape, 'auto_generated', False)
        ]
        had_reviewed_annotation = os.path.isfile(annotation_path)
        review_details = pending_details(annotation_path)
        human_modified = bool(review_details.get('human_modified'))
        save_retained_shapes = bool(
            retained_shapes and (
                self.dirty or human_modified or
                not had_reviewed_annotation))

        # Preserve work that the user drew manually while reviewing. Save only
        # those non-AI shapes as a normal label before deleting the provisional
        # file. Temporarily swapping the canvas list avoids mutating the live UI
        # until every disk operation has succeeded.
        if save_retained_shapes:
            original_shapes = self.canvas.shapes
            self.canvas.shapes = retained_shapes
            try:
                saved = self.save_labels(annotation_path)
            finally:
                self.canvas.shapes = original_shapes
            if not saved:
                self.set_auto_annotate_status(
                    u'Could not save the retained manual annotations.',
                    'error')
                return False

        try:
            discarded = discard_pending(annotation_path)
        except OSError as error:
            self.set_auto_annotate_status(
                u'Could not clear AI annotations: {}'.format(error),
                'error')
            return False
        if not discarded:
            self.set_auto_annotate_status(
                u'Pending label is missing; nothing was cleared.', 'warning')
            return False

        current_file = self.file_path
        self.set_clean()
        if not self.load_file(current_file):
            self.set_auto_annotate_status(
                u'AI annotations were cleared, but the image could not be '
                u'reloaded.', 'error')
            return False
        self.refresh_file_item_annotation(current_file)
        if save_retained_shapes:
            message = u'AI annotations cleared; manual annotations saved.'
        elif had_reviewed_annotation:
            message = u'AI result cleared; previous reviewed label restored.'
        else:
            message = u'AI annotations cleared; image is unannotated.'
        self.set_auto_annotate_status(message, 'success')
        return True

    def open_next_after_completion(self):
        """Advance after a save/review even when the active filter changed."""
        visible_indices = self.visible_image_indices()
        if not visible_indices:
            if self.current_file_filter() != u'all':
                self.reset_state()
                self.canvas.setEnabled(False)
                self.update_file_list_summary()
            return
        next_indices = [
            index for index in visible_indices if index > self.cur_img_idx
        ]
        if next_indices:
            target_index = next_indices[0]
        elif self.cur_img_idx not in visible_indices:
            target_index = visible_indices[0]
        else:
            return
        self.cur_img_idx = target_index
        self.load_file(self.m_img_list[target_index])

    def clear_no_object_marker(self, remove_file=True):
        annotation_path = self.yolo_annotation_path()
        if remove_file and annotation_path and os.path.isfile(annotation_path):
            if os.path.getsize(annotation_path) == 0:
                os.remove(annotation_path)
        self.is_negative_image = False
        self.yolo_warning_count = 0
        self.update_annotation_status()
        self.refresh_file_item_annotation(self.file_path)
        self.refresh_yolo_class_panel()

    def mark_no_object(self, checked=False):
        if not checked:
            self.clear_no_object_marker(remove_file=True)
            self.set_clean()
            self.status(u'No-object marker removed')
            return

        if not self.file_path or self.label_file_format != LabelFileFormat.YOLO:
            self.set_no_object_checked(False)
            QMessageBox.warning(
                self, u'No Object',
                u'No Object is available only for an open image in YOLO mode.')
            return
        if not self.no_shapes():
            self.set_no_object_checked(False)
            QMessageBox.warning(
                self, u'No Object',
                u'Delete all bounding boxes before marking this image as negative.')
            return

        annotation_path = self.yolo_annotation_path()
        if os.path.isfile(annotation_path) and os.path.getsize(annotation_path) > 0:
            self.set_no_object_checked(False)
            QMessageBox.warning(
                self, u'No Object',
                u'The YOLO label is not empty and will not be overwritten.')
            return

        output_dir = os.path.dirname(annotation_path)
        if not os.path.isdir(output_dir):
            os.makedirs(output_dir)
        with open(annotation_path, 'w', encoding='utf-8'):
            pass

        self.is_negative_image = True
        self.set_clean()
        self.update_annotation_status()
        self.refresh_file_item_annotation(self.file_path)
        self.refresh_yolo_class_panel()
        self.status(u'Confirmed negative: %s' % annotation_path)

    def reset_state(self):
        self.items_to_shapes.clear()
        self.shapes_to_items.clear()
        self.label_list.clear()
        self.file_path = None
        self.image_data = None
        self.label_file = None
        self.canvas.reset_state()
        self.label_coordinates.clear()
        self.combo_box.cb.clear()
        self.is_negative_image = False
        # Clear any overlay state left by older proposal-based sessions.
        self.clear_auto_annotations()
        self._auto_annotate_target_path = None
        self.update_annotation_status()

    def current_item(self):
        items = self.label_list.selectedItems()
        if items:
            return items[0]
        return None

    def add_recent_file(self, file_path):
        if file_path in self.recent_files:
            self.recent_files.remove(file_path)
        elif len(self.recent_files) >= self.max_recent:
            self.recent_files.pop()
        self.recent_files.insert(0, file_path)

    def beginner(self):
        return self._beginner

    def advanced(self):
        return not self.beginner()

    def show_tutorial_dialog(self, browser='default', link=None):
        if link is None:
            link = self.screencast

        if browser.lower() == 'default':
            wb.open(link, new=2)
        elif browser.lower() == 'chrome' and self.os_name == 'Windows':
            if shutil.which(browser.lower()):  # 'chrome' not in wb._browsers in windows
                wb.register('chrome', None, wb.BackgroundBrowser('chrome'))
            else:
                chrome_path="D:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe"
                if os.path.isfile(chrome_path):
                    wb.register('chrome', None, wb.BackgroundBrowser(chrome_path))
            try:
                wb.get('chrome').open(link, new=2)
            except:
                wb.open(link, new=2)
        elif browser.lower() in wb._browsers:
            wb.get(browser.lower()).open(link, new=2)

    def show_default_tutorial_dialog(self):
        self.show_tutorial_dialog(browser='default')

    def show_info_dialog(self):
        from libs.__init__ import __version__
        msg = u'Name:{0} \nApp Version:{1} \n{2} '.format(__appname__, __version__, sys.version_info)
        QMessageBox.information(self, u'Information', msg)

    def show_shortcuts_dialog(self):
        self.show_tutorial_dialog(browser='default', link='https://github.com/tzutalin/labelImg#Hotkeys')

    def create_shape(self):
        assert self.beginner()
        self.canvas.set_editing(False)
        self.actions.create.setEnabled(False)

    def toggle_drawing_sensitive(self, drawing=True):
        """In the middle of drawing, toggling between modes should be disabled."""
        self.actions.editMode.setEnabled(not drawing)
        if not drawing and self.beginner():
            # Cancel creation.
            print('Cancel creation.')
            self.canvas.set_editing(True)
            self.canvas.restore_cursor()
            self.actions.create.setEnabled(True)

    def toggle_draw_mode(self, edit=True):
        self.canvas.set_editing(edit)
        self.actions.createMode.setEnabled(edit)
        self.actions.editMode.setEnabled(not edit)

    def set_create_mode(self):
        assert self.advanced()
        self.toggle_draw_mode(False)

    def set_edit_mode(self):
        assert self.advanced()
        self.toggle_draw_mode(True)
        self.label_selection_changed()

    def update_file_menu(self):
        curr_file_path = self.file_path

        def exists(filename):
            return os.path.exists(filename)
        menu = self.menus.recentFiles
        menu.clear()
        files = [f for f in self.recent_files if f !=
                 curr_file_path and exists(f)]
        for i, f in enumerate(files):
            icon = new_icon('labels')
            action = QAction(
                icon, '&%d %s' % (i + 1, QFileInfo(f).fileName()), self)
            action.triggered.connect(partial(self.load_recent, f))
            menu.addAction(action)

    def pop_label_list_menu(self, point):
        self.menus.labelList.exec_(self.label_list.mapToGlobal(point))

    def edit_label(self):
        if not self.canvas.editing():
            return
        item = self.current_item()
        if not item:
            return
        shape = self.items_to_shapes[item]
        text = self.label_dialog.pop_up(shape.label)
        if text is not None:
            shape.label = text
            self.apply_shape_review_style(shape)
            self.update_label_item(shape)
            item.setBackground(generate_color_by_text(text))
            self.canvas.update()
            self.set_dirty()
            self.update_combo_box()

    # Tzutalin 20160906 : Add file list and dock to move faster
    def file_item_double_clicked(self, item=None):
        if self.batch_auto_annotate_running:
            self.status(u'Cancel the batch before changing images')
            return
        self.cur_img_idx = self.m_img_list.index(ustr(item.text()))
        filename = self.m_img_list[self.cur_img_idx]
        if filename:
            self.load_file(filename)

    # Add chris
    def button_state(self, item=None):
        """ Function to handle difficult examples
        Update on each object """
        if not self.canvas.editing():
            return

        item = self.current_item()
        if not item:  # If not selected Item, take the first one
            item = self.label_list.item(self.label_list.count() - 1)

        difficult = self.diffc_button.isChecked()

        try:
            shape = self.items_to_shapes[item]
        except:
            pass
        # Checked and Update
        try:
            if difficult != shape.difficult:
                shape.difficult = difficult
                self.set_dirty()
            else:  # User probably changed item visibility
                self.canvas.set_shape_visible(shape, item.checkState() == Qt.Checked)
        except:
            pass

    # React to canvas signals.
    def shape_selection_changed(self, selected=False):
        shape = self.canvas.selected_shape
        selected = bool(
            selected and shape is not None and
            shape in self.canvas.shapes and
            shape in self.shapes_to_items)
        if self._no_selection_slot:
            self._no_selection_slot = False
        else:
            if selected:
                self.shapes_to_items[shape].setSelected(True)
            else:
                self.label_list.clearSelection()
        self.actions.delete.setEnabled(selected)
        self.actions.copy.setEnabled(selected)
        self.actions.edit.setEnabled(selected)
        self.actions.shapeLineColor.setEnabled(selected)
        self.actions.shapeFillColor.setEnabled(selected)

    @staticmethod
    def shape_geometry(shape):
        """Return the saved pixel x/y, width, height and area for a shape."""
        if shape is None or not shape.points:
            return 0, 0, 0, 0, 0

        points = [(point.x(), point.y()) for point in shape.points]
        x_min, y_min, x_max, y_max = LabelFile.convert_points_to_bnd_box(points)
        width = max(0, x_max - x_min)
        height = max(0, y_max - y_min)
        return x_min, y_min, width, height, width * height

    def label_item_text(self, shape):
        x, y, width, height, area = self.shape_geometry(shape)
        return u'{}  [x:{} y:{} w:{} h:{} area:{}]'.format(
            shape.label, x, y, width, height, area)

    def update_label_item(self, shape):
        """Refresh one row without treating its display text as a new label."""
        item = self.shapes_to_items.get(shape)
        if item is None:
            return

        signals_were_blocked = self.label_list.blockSignals(True)
        try:
            display_text = self.label_item_text(shape)
            item.setText(display_text)
            item.setToolTip(
                display_text + u' (pixels; x/y are top-left; area = w x h)')
        finally:
            self.label_list.blockSignals(signals_were_blocked)

    def shape_moved(self):
        """Keep geometry live while a box is moved or resized."""
        self.update_label_item(self.canvas.selected_shape)
        self.set_dirty()

    def add_label(self, shape):
        shape.paint_label = self.display_label_option.isChecked()
        item = HashableQListWidgetItem(self.label_item_text(shape))
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked)
        item.setBackground(generate_color_by_text(shape.label))
        item.setToolTip(
            item.text() + u' (pixels; x/y are top-left; area = w x h)')
        self.items_to_shapes[item] = shape
        self.shapes_to_items[shape] = item
        self.label_list.addItem(item)
        for action in self.actions.onShapesPresent:
            action.setEnabled(True)
        self.update_combo_box()
        self.update_annotation_status()

    def remove_label(self, shape):
        if shape is None:
            # print('rm empty label')
            return False
        item = self.shapes_to_items.pop(shape, None)
        if item is None:
            return False
        self.label_list.takeItem(self.label_list.row(item))
        self.items_to_shapes.pop(item, None)
        self.update_combo_box()
        self.update_annotation_status()
        return True

    def load_labels(self, shapes):
        s = []
        for label, points, line_color, fill_color, difficult in shapes:
            shape = Shape(label=label)
            for x, y in points:

                # Ensure the labels are within the bounds of the image. If not, fix them.
                x, y, snapped = self.canvas.snap_point_to_canvas(x, y)
                if snapped:
                    self.set_dirty()

                shape.add_point(QPointF(x, y))
            shape.difficult = difficult
            shape.close()
            s.append(shape)

            if line_color:
                shape.line_color = QColor(*line_color)
            else:
                shape.line_color = generate_color_by_text(label)

            if fill_color:
                shape.fill_color = QColor(*fill_color)
            else:
                shape.fill_color = generate_color_by_text(label)

            self.add_label(shape)
        self.update_combo_box()
        self.canvas.load_shapes(s)

    def update_combo_box(self):
        # Get the unique labels and add them to the Combobox.
        items_text_list = [str(shape.label) for shape in self.items_to_shapes.values()]

        unique_text_list = list(set(items_text_list))
        # Add a null row for showing all the labels
        unique_text_list.append("")
        unique_text_list.sort()

        self.combo_box.update_items(unique_text_list)

    def save_labels(self, annotation_file_path):
        annotation_file_path = ustr(annotation_file_path)
        if self.label_file is None:
            self.label_file = LabelFile()
            self.label_file.verified = self.canvas.verified

        def format_shape(s):
            return dict(label=s.label,
                        line_color=s.line_color.getRgb(),
                        fill_color=s.fill_color.getRgb(),
                        points=[(p.x(), p.y()) for p in s.points],
                        # add chris
                        difficult=s.difficult)

        shapes = [format_shape(shape) for shape in self.canvas.shapes]
        # Can add different annotation formats here
        try:
            if self.label_file_format == LabelFileFormat.PASCAL_VOC:
                if annotation_file_path[-4:].lower() != ".xml":
                    annotation_file_path += XML_EXT
                self.label_file.save_pascal_voc_format(annotation_file_path, shapes, self.file_path, self.image_data,
                                                       self.line_color.getRgb(), self.fill_color.getRgb())
            elif self.label_file_format == LabelFileFormat.YOLO:
                if (annotation_file_path[-4:].lower() != ".txt" and
                        not annotation_file_path.endswith(PENDING_SUFFIX)):
                    annotation_file_path += TXT_EXT
                self.label_file.save_yolo_format(annotation_file_path, shapes, self.file_path, self.image_data, self.label_hist,
                                                 self.line_color.getRgb(), self.fill_color.getRgb())
            elif self.label_file_format == LabelFileFormat.CREATE_ML:
                if annotation_file_path[-5:].lower() != ".json":
                    annotation_file_path += JSON_EXT
                self.label_file.save_create_ml_format(annotation_file_path, shapes, self.file_path, self.image_data,
                                                      self.label_hist, self.line_color.getRgb(), self.fill_color.getRgb())
            else:
                self.label_file.save(annotation_file_path, shapes, self.file_path, self.image_data,
                                     self.line_color.getRgb(), self.fill_color.getRgb())
            print('Image:{0} -> Annotation:{1}'.format(self.file_path, annotation_file_path))
            return True
        except LabelFileError as e:
            self.error_message(u'Error saving label data', u'<b>%s</b>' % e)
            return False

    def copy_selected_shape(self):
        self.add_label(self.canvas.copy_selected_shape())
        # fix copy and delete
        self.shape_selection_changed(True)

    def combo_selection_changed(self, index):
        text = self.combo_box.cb.itemText(index)
        for i in range(self.label_list.count()):
            item = self.label_list.item(i)
            shape = self.items_to_shapes[item]
            if text == "":
                item.setCheckState(2)
            elif text != shape.label:
                item.setCheckState(0)
            else:
                item.setCheckState(2)

    def label_selection_changed(self):
        item = self.current_item()
        if item and self.canvas.editing():
            self._no_selection_slot = True
            self.canvas.select_shape(self.items_to_shapes[item])
            shape = self.items_to_shapes[item]
            # Add Chris
            self.diffc_button.setChecked(shape.difficult)

    def label_item_changed(self, item):
        shape = self.items_to_shapes.get(item)
        if shape is not None:
            self.canvas.set_shape_visible(shape, item.checkState() == Qt.Checked)

    # Callback functions:
    def new_shape(self):
        """Pop-up and give focus to the label editor.

        position MUST be in global coordinates.
        """
        if not self.use_default_label_checkbox.isChecked() or not self.default_label_text_line.text():
            if len(self.label_hist) > 0:
                self.label_dialog = LabelDialog(
                    parent=self, list_item=self.label_hist)

            # Sync single class mode from PR#106
            if self.single_class_mode.isChecked() and self.lastLabel:
                text = self.lastLabel
            else:
                text = self.label_dialog.pop_up(text=self.prev_label_text)
                self.lastLabel = text
        else:
            text = self.default_label_text_line.text()

        # Add Chris
        self.diffc_button.setChecked(False)
        if text is not None:
            self.prev_label_text = text
            generate_color = generate_color_by_text(text)
            shape = self.canvas.set_last_label(text, generate_color, generate_color)
            shape.auto_generated = False
            self.apply_shape_review_style(shape)
            if self.is_negative_image:
                self.clear_no_object_marker(remove_file=True)
            self.add_label(shape)
            if self.beginner():  # Switch to edit mode.
                self.canvas.set_editing(True)
                self.actions.create.setEnabled(True)
            else:
                self.actions.editMode.setEnabled(True)
            self.set_dirty()

            if text not in self.label_hist:
                self.label_hist.append(text)
        else:
            # self.canvas.undoLastLine()
            self.canvas.reset_all_lines()

    def scroll_request(self, delta, orientation):
        units = - delta / (8 * 15)
        bar = self.scroll_bars[orientation]
        bar.setValue(int(round(
            bar.value() + bar.singleStep() * units)))

    def set_zoom(self, value):
        self.actions.fitWidth.setChecked(False)
        self.actions.fitWindow.setChecked(False)
        self.zoom_mode = self.MANUAL_ZOOM
        # QSpinBox and QScrollBar require integers. High-resolution mouse
        # wheels and touchpads can emit fractional deltas under Python 3,
        # so normalize at the UI boundary instead of relying on PyQt's old
        # implicit conversion behavior.
        self.zoom_widget.setValue(int(round(value)))

    def add_zoom(self, increment=10):
        self.set_zoom(self.zoom_widget.value() + increment)

    def zoom_request(self, delta):
        # get the current scrollbar positions
        # calculate the percentages ~ coordinates
        h_bar = self.scroll_bars[Qt.Horizontal]
        v_bar = self.scroll_bars[Qt.Vertical]

        # get the current maximum, to know the difference after zooming
        h_bar_max = h_bar.maximum()
        v_bar_max = v_bar.maximum()

        # get the cursor position and canvas size
        # calculate the desired movement from 0 to 1
        # where 0 = move left
        #       1 = move right
        # up and down analogous
        cursor = QCursor()
        pos = cursor.pos()
        relative_pos = QWidget.mapFromGlobal(self, pos)

        cursor_x = relative_pos.x()
        cursor_y = relative_pos.y()

        w = self.scroll_area.width()
        h = self.scroll_area.height()

        # the scaling from 0 to 1 has some padding
        # you don't have to hit the very leftmost pixel for a maximum-left movement
        margin = 0.1
        move_x = (cursor_x - margin * w) / (w - 2 * margin * w)
        move_y = (cursor_y - margin * h) / (h - 2 * margin * h)

        # clamp the values from 0 to 1
        move_x = min(max(move_x, 0), 1)
        move_y = min(max(move_y, 0), 1)

        # zoom in
        units = delta / (8 * 15)
        scale = 10
        self.add_zoom(scale * units)

        # get the difference in scrollbar values
        # this is how far we can move
        d_h_bar_max = h_bar.maximum() - h_bar_max
        d_v_bar_max = v_bar.maximum() - v_bar_max

        # get the new scrollbar values
        new_h_bar_value = h_bar.value() + move_x * d_h_bar_max
        new_v_bar_value = v_bar.value() + move_y * d_v_bar_max

        h_bar.setValue(int(round(new_h_bar_value)))
        v_bar.setValue(int(round(new_v_bar_value)))

    def set_fit_window(self, value=True):
        if value:
            self.actions.fitWidth.setChecked(False)
        self.zoom_mode = self.FIT_WINDOW if value else self.MANUAL_ZOOM
        self.adjust_scale()

    def set_fit_width(self, value=True):
        if value:
            self.actions.fitWindow.setChecked(False)
        self.zoom_mode = self.FIT_WIDTH if value else self.MANUAL_ZOOM
        self.adjust_scale()

    def toggle_polygons(self, value):
        for item, shape in self.items_to_shapes.items():
            item.setCheckState(Qt.Checked if value else Qt.Unchecked)

    def load_file(self, file_path=None):
        """Load the specified file, or the last opened file if None."""
        self.reset_state()
        self.canvas.setEnabled(False)
        if file_path is None:
            file_path = self.settings.get(SETTING_FILENAME)

        # Make sure that filePath is a regular python string, rather than QString
        file_path = ustr(file_path)

        # Fix bug: An  index error after select a directory when open a new file.
        unicode_file_path = ustr(file_path)
        unicode_file_path = os.path.abspath(unicode_file_path)
        # Tzutalin 20160906 : Add file list and dock to move faster
        # Highlight the file item
        if unicode_file_path and self.file_list_widget.count() > 0:
            if unicode_file_path in self.m_img_list:
                index = self.m_img_list.index(unicode_file_path)
                file_widget_item = self.file_list_widget.item(index)
                self.file_list_widget.clearSelection()
                self.file_list_widget.setCurrentItem(file_widget_item)
                file_widget_item.setSelected(True)
                self.file_list_widget.scrollToItem(
                    file_widget_item, QAbstractItemView.PositionAtCenter)
                self.queue_event(partial(
                    self.file_list_widget.scrollToItem,
                    file_widget_item, QAbstractItemView.PositionAtCenter))
            else:
                self.file_list_widget.clear()
                self.m_img_list.clear()

        if unicode_file_path and os.path.exists(unicode_file_path):
            if LabelFile.is_label_file(unicode_file_path):
                try:
                    self.label_file = LabelFile(unicode_file_path)
                except LabelFileError as e:
                    self.error_message(u'Error opening file',
                                       (u"<p><b>%s</b></p>"
                                        u"<p>Make sure <i>%s</i> is a valid label file.")
                                       % (e, unicode_file_path))
                    self.status("Error reading %s" % unicode_file_path)
                    return False
                self.image_data = self.label_file.image_data
                self.line_color = QColor(*self.label_file.lineColor)
                self.fill_color = QColor(*self.label_file.fillColor)
                self.canvas.verified = self.label_file.verified
            else:
                # Load image:
                # read data first and store for saving into label file.
                self.image_data = read(unicode_file_path, None)
                self.label_file = None
                self.canvas.verified = False

            if isinstance(self.image_data, QImage):
                image = self.image_data
            else:
                image = QImage.fromData(self.image_data)
            if image.isNull():
                self.error_message(u'Error opening file',
                                   u"<p>Make sure <i>%s</i> is a valid image file." % unicode_file_path)
                self.status("Error reading %s" % unicode_file_path)
                return False
            self.status("Loaded %s" % os.path.basename(unicode_file_path))
            self.image = image
            self.file_path = unicode_file_path
            self.canvas.load_pixmap(QPixmap.fromImage(image))
            if self.label_file:
                self.load_labels(self.label_file.shapes)
            self.set_clean()
            self.canvas.setEnabled(True)
            self.adjust_scale(initial=True)
            self.paint_canvas()
            self.add_recent_file(self.file_path)
            self.toggle_actions(True)
            self.show_bounding_box_from_annotation_file(file_path)
            self.update_annotation_status()

            counter = self.counter_str()
            self.setWindowTitle(__appname__ + ' ' + file_path + ' ' + counter)

            # Default : select last item if there is at least one item
            if self.label_list.count():
                self.label_list.setCurrentItem(self.label_list.item(self.label_list.count() - 1))
                self.label_list.item(self.label_list.count() - 1).setSelected(True)

            self.canvas.setFocus(True)
            self.update_file_list_summary()
            return True
        return False

    def counter_str(self):
        """
        Converts image counter to string representation.
        """
        return '[{} / {}]'.format(self.cur_img_idx + 1, self.img_count)

    def show_bounding_box_from_annotation_file(self, file_path):
        if self.default_save_dir is not None:
            basename = os.path.basename(os.path.splitext(file_path)[0])
            xml_path = os.path.join(self.default_save_dir, basename + XML_EXT)
            txt_path = os.path.join(self.default_save_dir, basename + TXT_EXT)
            json_path = os.path.join(self.default_save_dir, basename + JSON_EXT)

            """Annotation file priority:
            PascalXML > YOLO
            """
            if os.path.isfile(xml_path):
                self.load_pascal_xml_by_filename(xml_path)
            elif is_pending(txt_path):
                self.load_yolo_txt_by_filename(
                    pending_annotation_path(txt_path))
            elif os.path.isfile(txt_path):
                self.load_yolo_txt_by_filename(txt_path)
            elif os.path.isfile(json_path):
                self.load_create_ml_json_by_filename(json_path, file_path)

        else:
            xml_path = os.path.splitext(file_path)[0] + XML_EXT
            txt_path = os.path.splitext(file_path)[0] + TXT_EXT
            if os.path.isfile(xml_path):
                self.load_pascal_xml_by_filename(xml_path)
            elif is_pending(txt_path):
                self.load_yolo_txt_by_filename(
                    pending_annotation_path(txt_path))
            elif os.path.isfile(txt_path):
                self.load_yolo_txt_by_filename(txt_path)

    def resizeEvent(self, event):
        if self.canvas and not self.image.isNull()\
           and self.zoom_mode != self.MANUAL_ZOOM:
            self.adjust_scale()
        super(MainWindow, self).resizeEvent(event)

    def paint_canvas(self):
        assert not self.image.isNull(), "cannot paint null image"
        self.canvas.scale = 0.01 * self.zoom_widget.value()
        self.canvas.label_font_size = int(0.02 * max(self.image.width(), self.image.height()))
        self.canvas.adjustSize()
        self.canvas.update()

    def adjust_scale(self, initial=False):
        value = self.scalers[self.FIT_WINDOW if initial else self.zoom_mode]()
        self.zoom_widget.setValue(int(100 * value))

    def scale_fit_window(self):
        """Figure out the size of the pixmap in order to fit the main widget."""
        e = 2.0  # So that no scrollbars are generated.
        w1 = self.scroll_area.viewport().width() - e
        h1 = self.scroll_area.viewport().height() - e
        a1 = w1 / h1
        # Calculate a new scale value based on the pixmap's aspect ratio.
        w2 = self.canvas.pixmap.width() - 0.0
        h2 = self.canvas.pixmap.height() - 0.0
        a2 = w2 / h2
        return w1 / w2 if a2 >= a1 else h1 / h2

    def scale_fit_width(self):
        # The epsilon does not seem to work too well here.
        w = self.scroll_area.viewport().width() - 2.0
        return w / self.canvas.pixmap.width()

    def closeEvent(self, event):
        if not self.shutdown_auto_annotate():
            if self.batch_progress_dialog.running:
                event.ignore()
                return
            QMessageBox.information(
                self, u'Auto Annotate',
                u'Inference is still running and cannot be interrupted '
                u'safely. Cancellation was requested; close the app again '
                u'after the current inference returns.')
            event.ignore()
            return
        if not self.may_continue():
            event.ignore()
            return
        self.auto_annotate_dialog.shutdown_compute_environment_worker()
        if hasattr(self, 'analysis_page'):
            self.analysis_page.shutdown()
        settings = self.settings
        # If it loads images from dir, don't load it at the beginning
        if self.dir_name is None:
            settings[SETTING_FILENAME] = self.file_path if self.file_path else ''
        else:
            settings[SETTING_FILENAME] = ''

        settings[SETTING_WIN_SIZE] = self.size()
        settings[SETTING_WIN_POSE] = self.pos()
        settings[SETTING_WIN_STATE] = self.saveState()
        settings[SETTING_LINE_COLOR] = self.line_color
        settings[SETTING_FILL_COLOR] = self.fill_color
        settings[SETTING_RECENT_FILES] = self.recent_files
        settings[SETTING_ADVANCE_MODE] = not self._beginner
        if self.default_save_dir and os.path.exists(self.default_save_dir):
            settings[SETTING_SAVE_DIR] = ustr(self.default_save_dir)
        else:
            settings[SETTING_SAVE_DIR] = ''

        if self.last_open_dir and os.path.exists(self.last_open_dir):
            settings[SETTING_LAST_OPEN_DIR] = self.last_open_dir
        else:
            settings[SETTING_LAST_OPEN_DIR] = ''

        settings[SETTING_AUTO_SAVE] = self.auto_saving.isChecked()
        settings[SETTING_SINGLE_CLASS] = self.single_class_mode.isChecked()
        settings[SETTING_PAINT_LABEL] = self.display_label_option.isChecked()
        settings[SETTING_DRAW_SQUARE] = self.draw_squares_option.isChecked()
        settings[SETTING_LABEL_FILE_FORMAT] = self.label_file_format
        settings[SETTING_AUTO_ANNOTATE_BOX_THRESHOLD] = \
            self.auto_annotate_params['box_threshold']
        settings[SETTING_AUTO_ANNOTATE_TEXT_THRESHOLD] = \
            self.auto_annotate_params['text_threshold']
        settings[SETTING_AUTO_ANNOTATE_MODEL] = \
            self.auto_annotate_params['model']
        settings[SETTING_AUTO_ANNOTATE_MODE] = \
            self.auto_annotate_params['mode']
        settings[SETTING_AUTO_ANNOTATE_CUSTOM_MODEL_PATH] = \
            self.auto_annotate_params['custom_model_path']
        settings[SETTING_AUTO_ANNOTATE_CONFIDENCE_THRESHOLD] = \
            self.auto_annotate_params['confidence_threshold']
        settings[SETTING_AUTO_ANNOTATE_IOU_THRESHOLD] = \
            self.auto_annotate_params['iou_threshold']
        settings[SETTING_AUTO_ANNOTATE_DEVICE] = \
            self.auto_annotate_params['device']
        settings.save()

    def load_recent(self, filename):
        if self.may_continue():
            self.load_file(filename)

    def scan_all_images(self, folder_path):
        extensions = ['.%s' % fmt.data().decode("ascii").lower() for fmt in QImageReader.supportedImageFormats()]
        images = []

        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(tuple(extensions)):
                    relative_path = os.path.join(root, file)
                    path = ustr(os.path.abspath(relative_path))
                    images.append(path)
        natural_sort(images, key=lambda x: x.lower())
        return images

    def change_save_dir_dialog(self, _value=False):
        if self.auto_annotate_job_running():
            self.set_auto_annotate_status(
                u'Cancel AI annotation before changing the label folder.',
                'warning')
            return
        if self.default_save_dir is not None:
            path = ustr(self.default_save_dir)
        else:
            path = '.'

        dir_path = ustr(QFileDialog.getExistingDirectory(self,
                                                         '%s - Save annotations to the directory' % __appname__, path,  QFileDialog.ShowDirsOnly
                                                         | QFileDialog.DontResolveSymlinks))

        if dir_path is not None and len(dir_path) > 1:
            self.default_save_dir = dir_path
            self.refresh_file_list_annotations()
            self.update_annotation_status()

        self.statusBar().showMessage('%s . Annotation will be saved to %s' %
                                     ('Change saved folder', self.default_save_dir))
        self.statusBar().show()

    def open_annotation_dialog(self, _value=False):
        if self.file_path is None:
            self.statusBar().showMessage('Please select image first')
            self.statusBar().show()
            return

        path = os.path.dirname(ustr(self.file_path))\
            if self.file_path else '.'
        if self.label_file_format == LabelFileFormat.PASCAL_VOC:
            filters = "Open Annotation XML file (%s)" % ' '.join(['*.xml'])
            filename = ustr(QFileDialog.getOpenFileName(self, '%s - Choose a xml file' % __appname__, path, filters))
            if filename:
                if isinstance(filename, (tuple, list)):
                    filename = filename[0]
            self.load_pascal_xml_by_filename(filename)

    def open_dir_dialog(self, _value=False, dir_path=None, silent=False):
        if self.auto_annotate_job_running():
            self.set_auto_annotate_status(
                u'Cancel AI annotation before opening another directory.',
                'warning')
            return
        if not self.may_continue():
            return

        default_open_dir_path = dir_path if dir_path else '.'
        if self.last_open_dir and os.path.exists(self.last_open_dir):
            default_open_dir_path = self.last_open_dir
        else:
            default_open_dir_path = os.path.dirname(self.file_path) if self.file_path else '.'
        if silent != True:
            target_dir_path = ustr(QFileDialog.getExistingDirectory(self,
                                                                    '%s - Open Directory' % __appname__, default_open_dir_path,
                                                                    QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks))
        else:
            target_dir_path = ustr(default_open_dir_path)
        self.last_open_dir = target_dir_path
        self.import_dir_images(target_dir_path)

    def import_dir_images(self, dir_path):
        if self.auto_annotate_job_running():
            self.set_auto_annotate_status(
                u'Cancel AI annotation before importing another directory.',
                'warning')
            return
        if not self.may_continue() or not dir_path:
            return

        self.last_open_dir = dir_path
        self.dir_name = dir_path
        self.file_path = None
        self.file_list_widget.clear()
        self.m_img_list = self.scan_all_images(dir_path)
        self.img_count = len(self.m_img_list)
        for imgPath in self.m_img_list:
            item = QListWidgetItem(imgPath)
            self.file_list_widget.addItem(item)
        self.refresh_file_list_annotations()
        self.open_next_image()

    def open_prev_image(self, _value=False):
        if self.analysis_mode:
            return
        if self.batch_auto_annotate_running:
            self.status(u'Cancel the batch before changing images')
            return
        # Proceeding prev image without dialog if having any label
        if self.auto_saving.isChecked():
            if self.default_save_dir is not None:
                if self.dirty is True:
                    self.save_file()
            else:
                self.change_save_dir_dialog()
                return

        if not self.may_continue():
            return

        if self.img_count <= 0:
            return

        if self.file_path is None:
            return

        visible_indices = self.visible_image_indices()
        previous_indices = [index for index in visible_indices if index < self.cur_img_idx]
        if previous_indices:
            self.cur_img_idx = previous_indices[-1]
            filename = self.m_img_list[self.cur_img_idx]
            if filename:
                self.load_file(filename)

    def open_next_image(self, _value=False):
        if self.analysis_mode:
            return
        if self.batch_auto_annotate_running:
            self.status(u'Cancel the batch before changing images')
            return
        # Proceeding prev image without dialog if having any label
        if self.auto_saving.isChecked():
            if self.default_save_dir is not None:
                if self.dirty is True:
                    self.save_file()
            else:
                self.change_save_dir_dialog()
                return

        if not self.may_continue():
            return

        if self.img_count <= 0:
            return

        filename = None
        visible_indices = self.visible_image_indices()
        if not visible_indices:
            return
        if self.file_path is None:
            self.cur_img_idx = visible_indices[0]
            filename = self.m_img_list[self.cur_img_idx]
        else:
            next_indices = [index for index in visible_indices if index > self.cur_img_idx]
            if next_indices:
                self.cur_img_idx = next_indices[0]
                filename = self.m_img_list[self.cur_img_idx]

        if filename:
            self.load_file(filename)

    def open_file(self, _value=False):
        if self.batch_auto_annotate_running:
            self.status(u'Cancel the batch before opening another file')
            return
        if not self.may_continue():
            return
        path = os.path.dirname(ustr(self.file_path)) if self.file_path else '.'
        formats = ['*.%s' % fmt.data().decode("ascii").lower() for fmt in QImageReader.supportedImageFormats()]
        filters = "Image & Label files (%s)" % ' '.join(formats + ['*%s' % LabelFile.suffix])
        filename = QFileDialog.getOpenFileName(self, '%s - Choose Image or Label file' % __appname__, path, filters)
        if filename:
            if isinstance(filename, (tuple, list)):
                filename = filename[0]
            self.cur_img_idx = 0
            self.img_count = 1
            self.load_file(filename)

    def save_file(self, _value=False):
        if self.batch_auto_annotate_running:
            self.status(u'Cancel the batch before saving manual edits')
            return
        if self.default_save_dir is not None and len(ustr(self.default_save_dir)):
            if self.file_path:
                image_file_name = os.path.basename(self.file_path)
                saved_file_name = os.path.splitext(image_file_name)[0]
                saved_path = os.path.join(ustr(self.default_save_dir), saved_file_name)
                self._save_file(saved_path)
        else:
            image_file_dir = os.path.dirname(self.file_path)
            image_file_name = os.path.basename(self.file_path)
            saved_file_name = os.path.splitext(image_file_name)[0]
            saved_path = os.path.join(image_file_dir, saved_file_name)
            self._save_file(saved_path if self.label_file
                            else self.save_file_dialog(remove_ext=False))

    def save_file_as(self, _value=False):
        assert not self.image.isNull(), "cannot save empty image"
        self._save_file(self.save_file_dialog())

    def save_file_dialog(self, remove_ext=True):
        caption = '%s - Choose File' % __appname__
        filters = 'File (*%s)' % LabelFile.suffix
        open_dialog_path = self.current_path()
        dlg = QFileDialog(self, caption, open_dialog_path, filters)
        dlg.setDefaultSuffix(LabelFile.suffix[1:])
        dlg.setAcceptMode(QFileDialog.AcceptSave)
        filename_without_extension = os.path.splitext(self.file_path)[0]
        dlg.selectFile(filename_without_extension)
        dlg.setOption(QFileDialog.DontUseNativeDialog, False)
        if dlg.exec_():
            full_file_path = ustr(dlg.selectedFiles()[0])
            if remove_ext:
                return os.path.splitext(full_file_path)[0]  # Return file path without the extension.
            else:
                return full_file_path
        return ''

    def _save_file(self, annotation_file_path):
        pending_final_path = None
        pending_was_edited = False
        if (annotation_file_path and
                self.label_file_format == LabelFileFormat.YOLO):
            final_path = self.yolo_annotation_path()
            if final_path and is_pending(final_path):
                pending_final_path = final_path
                pending_was_edited = bool(self.dirty)
                annotation_file_path = pending_annotation_path(final_path)
        if annotation_file_path and self.save_labels(annotation_file_path):
            if (pending_final_path is not None and
                    not self.update_pending_review_details(
                        pending_final_path,
                        {'human_modified': True}
                        if pending_was_edited else None)):
                return
            if self.label_file_format == LabelFileFormat.YOLO:
                self.is_negative_image = self.no_shapes()
                self.update_annotation_status()
            self.refresh_file_item_annotation(self.file_path)
            self.refresh_yolo_class_panel()
            self.set_clean()
            self.statusBar().showMessage('Saved to  %s' % annotation_file_path)
            self.statusBar().show()

    def close_file(self, _value=False):
        if not self.may_continue():
            return
        self.reset_state()
        self.set_clean()
        self.toggle_actions(False)
        self.canvas.setEnabled(False)
        self.actions.saveAs.setEnabled(False)

    def associated_annotation_paths(self, image_path):
        """Return label files controlled by Delete Image for one image."""
        annotation_path = self.annotation_path_for_image(image_path)
        if not annotation_path:
            return []
        paths = [annotation_path]
        if self.label_file_format == LabelFileFormat.YOLO:
            paths.append(pending_annotation_path(annotation_path))
        return paths

    def images_sharing_annotation_path(self, image_path):
        """Return other loaded images mapped to this image's label path."""
        annotation_path = self.annotation_path_for_image(image_path)
        if not annotation_path:
            return []
        normalized_path = os.path.normcase(os.path.abspath(annotation_path))
        normalized_image = os.path.normcase(os.path.abspath(image_path))
        shared_images = []
        for other_image in self.m_img_list:
            other_image = ustr(other_image)
            if os.path.normcase(os.path.abspath(other_image)) == \
                    normalized_image:
                continue
            other_annotation = self.annotation_path_for_image(other_image)
            if (other_annotation and
                    os.path.normcase(os.path.abspath(other_annotation)) ==
                    normalized_path):
                shared_images.append(other_image)
        return shared_images

    def build_delete_image_confirmation(
            self, image_path, label_paths, shared_images=None):
        """Build the destructive confirmation with label deletion enabled."""
        shared_images = list(shared_images or [])
        existing_labels = [
            path for path in label_paths if os.path.isfile(path)]
        message = QMessageBox(self)
        message.setIcon(QMessageBox.Warning)
        message.setWindowTitle(u'Delete Image')
        message.setText(u'Permanently delete this image?')

        details = [u'Image: {}'.format(image_path)]
        if existing_labels:
            details.append(
                u'Associated label file(s):\n{}'.format(
                    u'\n'.join(existing_labels)))
        else:
            details.append(u'No associated label file currently exists.')
        if self.dirty:
            details.append(u'Unsaved box edits will also be discarded.')
        if shared_images:
            details.append(
                u'The shared label path is also used by {} other image(s), '
                u'so label deletion is disabled to prevent data loss.'.format(
                    len(shared_images)))
        details.append(u'This action cannot be undone.')
        message.setInformativeText(u'\n\n'.join(details))

        delete_labels = QCheckBox(
            u'Also delete associated label files', message)
        delete_labels.setChecked(not shared_images)
        delete_labels.setEnabled(not shared_images)
        if hasattr(message, 'setCheckBox'):
            message.setCheckBox(delete_labels)
        else:
            layout = message.layout()
            layout.addWidget(
                delete_labels, layout.rowCount(), 0, 1,
                layout.columnCount())

        message.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        message.setDefaultButton(QMessageBox.Cancel)
        delete_button = message.button(QMessageBox.Yes)
        if delete_button is not None:
            delete_button.setText(u'Delete')
        return message, delete_labels

    def confirm_delete_image(self, image_path, label_paths, shared_images=None):
        """Return ``(confirmed, delete_labels)`` for the current image."""
        message, delete_labels = self.build_delete_image_confirmation(
            image_path, label_paths, shared_images)
        confirmed = message.exec_() == QMessageBox.Yes
        return confirmed, bool(
            delete_labels.isEnabled() and delete_labels.isChecked())

    def remove_deleted_image_from_ui(self, image_path, original_index):
        """Remove one deleted image and select its nearest visible neighbor."""
        if image_path in self.recent_files:
            self.recent_files.remove(image_path)

        if image_path in self.m_img_list:
            actual_index = self.m_img_list.index(image_path)
            self.m_img_list.pop(actual_index)
            if actual_index < self.file_list_widget.count():
                self.file_list_widget.takeItem(actual_index)
            original_index = actual_index

        self.img_count = len(self.m_img_list)
        self.reset_state()
        self.set_clean()
        self.toggle_actions(False)
        self.canvas.setEnabled(False)
        self.actions.saveAs.setEnabled(False)
        self.refresh_file_list_annotations()

        visible_indices = self.visible_image_indices()
        if visible_indices:
            following = [
                index for index in visible_indices if index >= original_index]
            target_index = following[0] if following else visible_indices[-1]
            self.cur_img_idx = target_index
            self.load_file(self.m_img_list[target_index])
        else:
            self.cur_img_idx = 0
            self.update_file_list_summary()
            self.setWindowTitle(__appname__)

        self.refresh_yolo_class_panel()
        if hasattr(self, 'analysis_page'):
            label_dir = (ustr(self.default_save_dir)
                         if self.default_save_dir is not None and
                         len(ustr(self.default_save_dir)) else None)
            self.analysis_page.set_context(
                self.m_img_list, label_dir, self.label_hist,
                auto_start=False)

    def delete_image(self):
        """Permanently delete the current image and optional label files."""
        if self.analysis_mode:
            QMessageBox.information(
                self, u'Delete Image',
                u'Return to the annotation page before deleting an image.')
            return False
        if self.auto_annotate_job_running():
            self.set_auto_annotate_status(
                u'Cancel AI annotation before deleting an image.', 'warning')
            return False
        analysis_thread = getattr(
            getattr(self, 'analysis_page', None), 'thread', None)
        if analysis_thread is not None and analysis_thread.isRunning():
            QMessageBox.information(
                self, u'Delete Image',
                u'Wait for Dataset Analysis to finish before deleting an '
                u'image.')
            return False

        delete_path = ustr(self.file_path) if self.file_path else None
        if not delete_path:
            return False
        label_paths = self.associated_annotation_paths(delete_path)
        shared_images = self.images_sharing_annotation_path(delete_path)
        confirmed, delete_labels = self.confirm_delete_image(
            delete_path, label_paths, shared_images)
        if not confirmed:
            return False
        # A test double or alternate dialog must not be able to bypass the
        # shared-label safety rule.
        delete_labels = bool(delete_labels and not shared_images)
        original_index = self.m_img_list.index(delete_path) \
            if delete_path in self.m_img_list else 0

        try:
            if os.path.exists(delete_path):
                os.remove(delete_path)
        except OSError as error:
            QMessageBox.critical(
                self, u'Delete Image',
                u'Could not delete the image:\n{}\n\n{}'.format(
                    delete_path, error))
            return False

        deleted_labels = []
        label_failures = []
        if delete_labels:
            for label_path in label_paths:
                if not os.path.exists(label_path):
                    continue
                try:
                    os.remove(label_path)
                    deleted_labels.append(label_path)
                except OSError as error:
                    label_failures.append(
                        u'{} ({})'.format(label_path, error))
            if self.label_file_format == LabelFileFormat.YOLO:
                annotation_path = self.annotation_path_for_image(delete_path)
                pending_path = pending_annotation_path(annotation_path)
                # Keep provenance when a locked pending label could not be
                # removed; the remaining file is still the source of truth.
                if not os.path.exists(pending_path):
                    try:
                        remove_pending_record(annotation_path)
                    except OSError as error:
                        label_failures.append(
                            u'Review metadata for {} ({})'.format(
                                annotation_path, error))

        self.remove_deleted_image_from_ui(delete_path, original_index)
        if label_failures:
            QMessageBox.warning(
                self, u'Delete Image',
                u'The image was deleted, but some label data could not be '
                u'deleted:\n\n{}'.format(u'\n'.join(label_failures)))
            self.status(u'Image deleted; some label files were kept', 10000)
        elif delete_labels:
            self.status(
                u'Deleted image and {} label file(s)'.format(
                    len(deleted_labels)), 10000)
        else:
            self.status(u'Deleted image; label files were kept', 10000)
        return True

    def reset_all(self):
        self.settings.reset()
        self.close()
        process = QProcess()
        process.startDetached(os.path.abspath(__file__))

    def may_continue(self):
        if not self.dirty:
            return True
        else:
            discard_changes = self.discard_changes_dialog()
            if discard_changes == QMessageBox.No:
                return True
            elif discard_changes == QMessageBox.Yes:
                self.save_file()
                return True
            else:
                return False

    def discard_changes_dialog(self):
        yes, no, cancel = QMessageBox.Yes, QMessageBox.No, QMessageBox.Cancel
        msg = u'You have unsaved changes, would you like to save them and proceed?\nClick "No" to undo all changes.'
        return QMessageBox.warning(self, u'Attention', msg, yes | no | cancel)

    def error_message(self, title, message):
        return QMessageBox.critical(self, title,
                                    '<p><b>%s</b></p>%s' % (title, message))

    def current_path(self):
        return os.path.dirname(self.file_path) if self.file_path else '.'

    def choose_color1(self):
        color = self.color_dialog.getColor(self.line_color, u'Choose line color',
                                           default=DEFAULT_LINE_COLOR)
        if color:
            self.line_color = color
            Shape.line_color = color
            self.canvas.set_drawing_color(color)
            self.canvas.update()
            self.set_dirty()

    def delete_selected_shape(self):
        shape = self.canvas.delete_selected()
        if shape is None:
            self.shape_selection_changed(False)
            return
        self.remove_label(shape)
        self.set_dirty()
        if self.no_shapes():
            for action in self.actions.onShapesPresent:
                action.setEnabled(False)

    def choose_shape_line_color(self):
        color = self.color_dialog.getColor(self.line_color, u'Choose Line Color',
                                           default=DEFAULT_LINE_COLOR)
        if color:
            self.canvas.selected_shape.line_color = color
            self.canvas.update()
            self.set_dirty()

    def choose_shape_fill_color(self):
        color = self.color_dialog.getColor(self.fill_color, u'Choose Fill Color',
                                           default=DEFAULT_FILL_COLOR)
        if color:
            self.canvas.selected_shape.fill_color = color
            self.canvas.update()
            self.set_dirty()

    def copy_shape(self):
        self.canvas.end_move(copy=True)
        self.add_label(self.canvas.selected_shape)
        self.set_dirty()

    def move_shape(self):
        self.canvas.end_move(copy=False)
        self.update_label_item(self.canvas.selected_shape)
        self.set_dirty()

    def load_predefined_classes(self, predef_classes_file):
        if os.path.exists(predef_classes_file) is True:
            with codecs.open(predef_classes_file, 'r', 'utf8') as f:
                for line in f:
                    line = line.strip()
                    if self.label_hist is None:
                        self.label_hist = [line]
                    else:
                        self.label_hist.append(line)

    def load_pascal_xml_by_filename(self, xml_path):
        if self.file_path is None:
            return
        if os.path.isfile(xml_path) is False:
            return

        self.set_format(FORMAT_PASCALVOC)

        t_voc_parse_reader = PascalVocReader(xml_path)
        shapes = t_voc_parse_reader.get_shapes()
        self.load_labels(shapes)
        self.canvas.verified = t_voc_parse_reader.verified

    def load_yolo_txt_by_filename(self, txt_path):
        if self.file_path is None:
            return
        if os.path.isfile(txt_path) is False:
            return

        self.set_format(FORMAT_YOLO)
        t_yolo_parse_reader = YoloReader(txt_path, self.image)
        shapes = t_yolo_parse_reader.get_shapes()
        warnings = t_yolo_parse_reader.get_warnings()
        if t_yolo_parse_reader.classes:
            self.label_hist[:] = t_yolo_parse_reader.classes
        self.yolo_warning_count = len(warnings)
        self.is_negative_image = len(shapes) == 0 and os.path.getsize(txt_path) == 0
        self.load_labels(shapes)
        if txt_path.endswith(PENDING_SUFFIX):
            annotation_path = txt_path[:-len(PENDING_SUFFIX)]
            details = pending_details(annotation_path)
            raw_indices = details.get('ai_shape_indices')
            if isinstance(raw_indices, (list, tuple)):
                ai_indices = {
                    index for index in raw_indices
                    if (isinstance(index, int) and
                        not isinstance(index, bool) and
                        0 <= index < len(self.canvas.shapes))
                }
            else:
                # Older single-image sidecars recorded only how many newly
                # detected boxes were appended after existing reviewed boxes.
                detected_boxes = details.get('detected_boxes')
                if (details.get('source') == 'single-auto-annotate' and
                        isinstance(detected_boxes, int) and
                        not isinstance(detected_boxes, bool)):
                    detected_boxes = max(
                        0, min(detected_boxes, len(self.canvas.shapes)))
                    ai_indices = set(range(
                        len(self.canvas.shapes) - detected_boxes,
                        len(self.canvas.shapes)))
                else:
                    # Legacy batch/missing/corrupt metadata cannot identify
                    # individual origins. Preserve the old, safe behavior by
                    # treating every pending row as AI until it is reviewed.
                    ai_indices = set(range(len(self.canvas.shapes)))
            for index, shape in enumerate(self.canvas.shapes):
                shape.auto_generated = index in ai_indices
                self.apply_shape_review_style(shape)
            self.canvas.update()
        self.canvas.verified = t_yolo_parse_reader.verified
        self.update_annotation_status()
        if warnings:
            for warning in warnings:
                print('YOLO WARNING: {}'.format(warning))
            summary = warnings[0]
            if len(warnings) > 1:
                summary += ' (+{} more)'.format(len(warnings) - 1)
            self.status(summary, 15000)

    def load_create_ml_json_by_filename(self, json_path, file_path):
        if self.file_path is None:
            return
        if os.path.isfile(json_path) is False:
            return

        self.set_format(FORMAT_CREATEML)

        create_ml_parse_reader = CreateMLReader(json_path, file_path)
        shapes = create_ml_parse_reader.get_shapes()
        self.load_labels(shapes)
        self.canvas.verified = create_ml_parse_reader.verified

    def copy_previous_bounding_boxes(self):
        current_index = self.m_img_list.index(self.file_path)
        if current_index - 1 >= 0:
            prev_file_path = self.m_img_list[current_index - 1]
            self.show_bounding_box_from_annotation_file(prev_file_path)
            self.save_file()

    def toggle_paint_labels_option(self):
        for shape in self.canvas.shapes:
            shape.paint_label = self.display_label_option.isChecked()

    def toggle_draw_square(self):
        self.canvas.set_drawing_shape_to_square(self.draw_squares_option.isChecked())

def inverted(color):
    return QColor(*[255 - v for v in color.getRgb()])


def read(filename, default=None):
    try:
        reader = QImageReader(filename)
        reader.setAutoTransform(True)
        return reader.read()
    except:
        return default


def get_main_app(argv=[]):
    """
    Standard boilerplate Qt application code.
    Do everything but app.exec_() -- so that we can test the application in one thread
    """
    # Reuse an existing instance: creating a second QApplication while
    # worker threads run is undefined behavior in Qt and intermittently
    # crashes the interpreter (observed on Windows/offscreen tests).
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName(__appname__)
    app.setWindowIcon(new_icon("app"))
    # Tzutalin 201705+: Accept extra agruments to change predefined class file
    argparser = argparse.ArgumentParser()
    argparser.add_argument("image_dir", nargs="?")
    argparser.add_argument("class_file",
                           default=os.path.join(os.path.dirname(__file__), "data", "predefined_classes.txt"),
                           nargs="?")
    argparser.add_argument("save_dir", nargs="?")
    args = argparser.parse_args(argv[1:])

    args.image_dir = args.image_dir and os.path.normpath(args.image_dir)
    args.class_file = args.class_file and os.path.normpath(args.class_file)
    args.save_dir = args.save_dir and os.path.normpath(args.save_dir)

    # Usage : labelImg.py image classFile saveDir
    win = MainWindow(args.image_dir,
                     args.class_file,
                     args.save_dir)
    win.show()
    return app, win


def main():
    """construct main app and run it"""
    app, _win = get_main_app(sys.argv)
    return app.exec_()

if __name__ == '__main__':
    sys.exit(main())
