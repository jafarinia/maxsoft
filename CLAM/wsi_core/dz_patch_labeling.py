# Copy-paste from `deepzoom_tiler_patch_label_camelyon17`
#  To label patches in clam method of slow patching (`create_patches.py`)
import xml.etree.ElementTree as ET

from PIL import Image
from shapely.geometry import Polygon

Image.MAX_IMAGE_PIXELS = None

VIEWER_SLIDE_NAME = 'slide'


def parse_xml(anno_path):
    tree = ET.ElementTree(file=anno_path)
    tumor_polygons = []
    exclusion_polygons = []
    root = tree.getroot()

    # Annotations of group "Exclusion", represent hole-shaped normal tissue areas in the tumor polygons.
    # Unofficial reference: https://academictorrents.com/details/fa82a73b0903c5a75cf24bc68a980727bb1a807e
    #  "Annotations belonging to group "metastases" represent tumor areas and annotations within group "normal" are
    #    non-tumor areas which have been cut-out from the original annotations in the "metastases" group."

    for annotation in root.findall('.//Annotation'):
        coords = []
        for coord in annotation.find('Coordinates'):
            coords.append((float(coord.attrib['X']), float(coord.attrib['Y'])))

        polygon = Polygon(coords)
        if annotation.attrib['PartOfGroup'] == 'Tumor':
            tumor_polygons.append(polygon)
        elif annotation.attrib['PartOfGroup'] == 'Exclusion':
            exclusion_polygons.append(polygon)

    return tumor_polygons, exclusion_polygons


def does_square_have_cancer(annotation_file, x, y, size):
    tumor_polygons, exclusion_polygons = parse_xml(annotation_file)
    # Note that when creating the polygon, order of the coordinates matter!
    #  Shapely doesn't enforce the polygon to be convex.
    tile = Polygon([(x, y), (x + size, y), (x + size, y + size), (x, y + size)])

    for tumor in tumor_polygons:
        if tile.intersects(tumor):
            for exclusion in exclusion_polygons:
                if tile.intersects(exclusion):
                    return 0
            return 1

    return 0