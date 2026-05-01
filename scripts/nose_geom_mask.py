import numpy as np
import matplotlib.pyplot as plt


## CONSTANTS ##
CIRCLE_CENTRE_X = -0.15
CIRCLE_CENTRE_Y = -0.1


## SUPPORT FUNCTIONS ##
def calculateUpperTangentGeometry(radius):
    """
    Calculate the upper tangent point, leftmost point, tangent line equation,
    and arc parameter limits for a circle centred at (-0.15, -0.1).

    Parameters
    ----------
    radius : float
        Circle radius. Must satisfy 0 < radius <= distance from origin to centre.

    Returns
    -------
    geometryDict : dict
        Dictionary containing the geometric quantities needed for plotting
        and point discretisation.
    """

    ## GEOMETRY CHECKS ##
    centreDistance = np.sqrt(CIRCLE_CENTRE_X**2 + CIRCLE_CENTRE_Y**2)

    if radius <= 0.0:
        raise ValueError("Radius must be greater than zero.")

    if radius > centreDistance:
        raise ValueError(
            "No real tangents exist from the origin for this radius. "
            f"Radius must be <= {centreDistance:.10f}."
        )

    ## ANGLE DEFINITIONS ##
    betaRad = np.arctan2(abs(CIRCLE_CENTRE_Y), abs(CIRCLE_CENTRE_X))
    alphaRad = np.arccos(radius / centreDistance)

    thetaUpperTangentRad = betaRad + alphaRad
    thetaLeftRad = np.pi

    ## KEY POINTS ##
    xUpperTangent = CIRCLE_CENTRE_X + radius * np.cos(thetaUpperTangentRad)
    yUpperTangent = CIRCLE_CENTRE_Y + radius * np.sin(thetaUpperTangentRad)

    xLeftPoint = CIRCLE_CENTRE_X - radius
    yLeftPoint = CIRCLE_CENTRE_Y

    ## TANGENT LINE ##
    tangentSlope = yUpperTangent / xUpperTangent
    tangentEquation = f"y = {tangentSlope:.10f} x"

    ## STORE RESULTS ##
    geometryDict = {
        "radius": radius,
        "centreDistance": centreDistance,
        "betaRad": betaRad,
        "alphaRad": alphaRad,
        "thetaUpperTangentRad": thetaUpperTangentRad,
        "thetaLeftRad": thetaLeftRad,
        "upperTangentPoint": (xUpperTangent, yUpperTangent),
        "leftPoint": (xLeftPoint, yLeftPoint),
        "tangentSlope": tangentSlope,
        "tangentEquation": tangentEquation
    }

    return geometryDict


## PLOTTING FUNCTION ##
def plotUpperTangentArc(radius):
    """
    Plot the upper arc between the upper tangent point and the leftmost point
    for a circle centred at (-0.15, -0.1), and print the parametric equation
    of the arc and the tangent line from the origin.

    Parameters
    ----------
    radius : float
        Circle radius.

    Returns
    -------
    geometryDict : dict
        Dictionary of calculated geometry data.
    """

    ## CALCULATE GEOMETRY ##
    geometryDict = calculateUpperTangentGeometry(radius)

    xUpperTangent, yUpperTangent = geometryDict["upperTangentPoint"]
    xLeftPoint, yLeftPoint = geometryDict["leftPoint"]
    thetaUpperTangentRad = geometryDict["thetaUpperTangentRad"]
    thetaLeftRad = geometryDict["thetaLeftRad"]
    tangentSlope = geometryDict["tangentSlope"]

    ## ARC COORDINATES ##
    thetaArcRad = np.linspace(thetaUpperTangentRad, thetaLeftRad, 400)
    xArc = CIRCLE_CENTRE_X + radius * np.cos(thetaArcRad)
    yArc = CIRCLE_CENTRE_Y + radius * np.sin(thetaArcRad)

    ## TANGENT LINE COORDINATES ##
    xLine = np.linspace(min(xUpperTangent, 0.0), max(xUpperTangent, 0.0), 200)
    yLine = tangentSlope * xLine

    ## PRINT RESULTS ##
    print("\nUpper tangent point:")
    print(f"T_upper = ({xUpperTangent:.8f}, {yUpperTangent:.8f})")

    print("\nLeftmost point:")
    print(f"P_left = ({xLeftPoint:.8f}, {yLeftPoint:.8f})")

    print("\nParametric equation of the upper arc:")
    print(f"x(theta) = {CIRCLE_CENTRE_X:.6f} + {radius:.6f} cos(theta)")
    print(f"y(theta) = {CIRCLE_CENTRE_Y:.6f} + {radius:.6f} sin(theta)")
    print(f"{thetaUpperTangentRad:.10f} <= theta <= {thetaLeftRad:.10f}   [radians]")

    print("\nEquation of tangent line from origin to upper tangent point:")
    print(f"y = {tangentSlope:.10f} x")

    ## PLOT ##
    plt.figure(figsize=(7, 7))
    plt.plot(xArc, yArc, label="Upper arc")
    plt.plot(xLine, yLine, "--", label="Tangent line")
    plt.scatter(
        [CIRCLE_CENTRE_X, 0.0, xUpperTangent, xLeftPoint],
        [CIRCLE_CENTRE_Y, 0.0, yUpperTangent, yLeftPoint],
        marker="o"
    )

    plt.text(CIRCLE_CENTRE_X, CIRCLE_CENTRE_Y, "  Centre", va="bottom")
    plt.text(0.0, 0.0, "  Origin", va="bottom")
    plt.text(xUpperTangent, yUpperTangent, "  Upper tangent", va="bottom")
    plt.text(xLeftPoint, yLeftPoint, "  Left point", va="top")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Upper arc from tangent point to leftmost point")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.show()

    return geometryDict


## GEOMETRY POINT GENERATION FUNCTION ##
def generateUpperMaskGeometryPoints(radius, numLinePoints=50, numArcPoints=100):
    """
    Convert the upper tangent line and upper arc into a discretised sequence of
    (x, y) points suitable for defining a geometry mask.

    The point order is:
        1. Origin
        2. Points along the tangent line to the upper tangent point
        3. Points along the arc from the upper tangent point to the leftmost point

    Parameters
    ----------
    radius : float
        Circle radius.
    numLinePoints : int, optional
        Number of points used to discretise the tangent line, including the
        origin and upper tangent point.
    numArcPoints : int, optional
        Number of points used to discretise the arc, including the upper tangent
        point and leftmost point.

    Returns
    -------
    geometryMaskPoints : ndarray of shape (N, 2)
        Combined array of (x, y) coordinates.
    linePoints : ndarray of shape (numLinePoints, 2)
        Discretised tangent line points.
    arcPoints : ndarray of shape (numArcPoints, 2)
        Discretised arc points.
    """

    ## INPUT CHECKS ##
    if numLinePoints < 2:
        raise ValueError("numLinePoints must be at least 2.")

    if numArcPoints < 2:
        raise ValueError("numArcPoints must be at least 2.")

    ## CALCULATE BASE GEOMETRY ##
    geometryDict = calculateUpperTangentGeometry(radius)

    xUpperTangent, yUpperTangent = geometryDict["upperTangentPoint"]
    thetaUpperTangentRad = geometryDict["thetaUpperTangentRad"]
    thetaLeftRad = geometryDict["thetaLeftRad"]

    ## DISCRETISE TANGENT LINE ##
    xLinePoints = np.linspace(0.0, xUpperTangent, numLinePoints)
    yLinePoints = np.linspace(0.0, yUpperTangent, numLinePoints)
    linePoints = np.column_stack((xLinePoints, yLinePoints))

    ## DISCRETISE ARC ##
    thetaArcRad = np.linspace(thetaUpperTangentRad, thetaLeftRad, numArcPoints)
    xArcPoints = CIRCLE_CENTRE_X + radius * np.cos(thetaArcRad)
    yArcPoints = CIRCLE_CENTRE_Y + radius * np.sin(thetaArcRad)
    arcPoints = np.column_stack((xArcPoints, yArcPoints))

    ## COMBINE WITHOUT DUPLICATING THE UPPER TANGENT POINT ##
    geometryMaskPoints = np.vstack((linePoints, arcPoints[1:, :]))

    return geometryMaskPoints, linePoints, arcPoints


## OPTIONAL VISUAL CHECK FUNCTION ##
def plotUpperMaskGeometryPoints(radius, numLinePoints=50, numArcPoints=100):
    """
    Plot the discretised geometry mask points for visual checking.

    Parameters
    ----------
    radius : float
        Circle radius.
    numLinePoints : int, optional
        Number of tangent line points.
    numArcPoints : int, optional
        Number of arc points.

    Returns
    -------
    geometryMaskPoints : ndarray
        Combined geometry mask points.
    """

    geometryMaskPoints, linePoints, arcPoints = generateUpperMaskGeometryPoints(
        radius=radius,
        numLinePoints=numLinePoints,
        numArcPoints=numArcPoints
    )

    plt.figure(figsize=(7, 7))
    plt.plot(linePoints[:, 0], linePoints[:, 1], "o-", label="Discretised tangent")
    plt.plot(arcPoints[:, 0], arcPoints[:, 1], "o-", label="Discretised arc")
    plt.plot(geometryMaskPoints[:, 0], geometryMaskPoints[:, 1], "-", label="Combined mask path")

    plt.scatter([CIRCLE_CENTRE_X, 0.0], [CIRCLE_CENTRE_Y, 0.0], marker="x")
    plt.text(CIRCLE_CENTRE_X, CIRCLE_CENTRE_Y, "  Centre", va="bottom")
    plt.text(0.0, 0.0, "  Origin", va="bottom")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Discretised upper geometry mask")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.show()

    return geometryMaskPoints


## SAVE CSV FUNCTION ##
def saveGeometryMaskPointsToCsv(
    radius,
    numLinePoints=50,
    numArcPoints=100,
    fileName="geometry_mask_points.csv"
):
    """
    Generate the discretised upper geometry mask points and save them to a CSV file.

    CSV columns:
        point_id, x, y

    Parameters
    ----------
    radius : float
        Circle radius.
    numLinePoints : int, optional
        Number of tangent line discretisation points.
    numArcPoints : int, optional
        Number of arc discretisation points.
    fileName : str, optional
        Output CSV filename.

    Returns
    -------
    geometryMaskPoints : ndarray
        Saved geometry mask points array.
    """

    ## GENERATE POINTS ##
    geometryMaskPoints, linePoints, arcPoints = generateUpperMaskGeometryPoints(
        radius=radius,
        numLinePoints=numLinePoints,
        numArcPoints=numArcPoints
    )

    ## CREATE OUTPUT ARRAY ##
    pointIds = np.arange(1, geometryMaskPoints.shape[0] + 1).reshape(-1, 1)

    outputArray = np.hstack((pointIds, geometryMaskPoints))

    ## SAVE CSV ##
    np.savetxt(
        fileName,
        outputArray,
        delimiter=",",
        header="point_id,x,y",
        comments="",
        fmt=["%d", "%.10f", "%.10f"]
    )

    print("\nGeometry mask points saved:")
    print(fileName)
    print(f"Total points saved = {geometryMaskPoints.shape[0]}")

    return geometryMaskPoints

testRadius = 0.04

saveGeometryMaskPointsToCsv(
    radius=testRadius,
    numLinePoints=60,
    numArcPoints=100,
    fileName="upper_mask_r004.csv"
)