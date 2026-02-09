import xml.etree.ElementTree as ET
from shapely.geometry import Polygon
from PIL import Image

# Allow PIL to work with extremely large images, if necessary.
Image.MAX_IMAGE_PIXELS = None


def parse_xml_bach(anno_path):
    """
    Parses a BACH XML annotation file and returns a list of tumor polygons.
    In the BACH annotations one finds regions under:
         ...  ...  ...


                ...


    We check the Region’s "Text" attribute; here we assume that regions with the text
    "Invasive carcinoma" represent tumor areas.
    """
    TISSUE_TYPE_TO_LABEL = {
        'Benign': 1,
        'Carcinoma in situ': 2, # {A01, A02, A03}.xml
        'In situ carcinoma': 2, # {A05, A08, A09, A10}/xml
        'Invasive carcinoma': 3, # A01.xml
        'Carcinoma invasive': 3, # A02.xml ... A10.xml
    }
    tree = ET.parse(anno_path)
    root = tree.getroot()
    tumor_polygons = []

    for annotation in root.findall('.//Annotation'):
        regions_elem = annotation.find('Regions')
        if regions_elem is None:
            continue

        for region in regions_elem.findall('Region'):
            tissue_type = region.attrib.get('Text')

            # Unfortunately, A01.xml uses a different structure to specify region label
            if tissue_type == '':
                attributes = region.find('Attributes')
                attribute = attributes.find('Attribute')
                tissue_type = attribute.attrib.get('Value')

            try:
                label = TISSUE_TYPE_TO_LABEL[tissue_type]
            except KeyError:
                print(f'In {anno_path} > {annotation} has the wrong structure')
                raise

            vertices_elem = region.find('Vertices')
            if vertices_elem is None:
                continue

            # Collect (x, y) coordinates from each Vertex element.
            coords = []
            for vertex in vertices_elem.findall('Vertex'):
                x = float(vertex.attrib.get('X'))
                y = float(vertex.attrib.get('Y'))
                coords.append((x, y))

            if coords:
                polygon = Polygon(coords)
                tumor_polygons.append((label, polygon))

    return tumor_polygons


def does_square_have_cancer_bach(tumor_polygons, x, y, size):
    """
    Given a BACH annotation file and the (x,y) coordinate and a square patch size,
    return 1 if the patch touches any annotated tumor area, and 0 otherwise.
    """
    tile = Polygon([
        (x, y),
        (x + size, y),
        (x + size, y + size),
        (x, y + size)
    ])

    for label, tumor in tumor_polygons:
        if tile.intersects(tumor):
            return label
    return 0
