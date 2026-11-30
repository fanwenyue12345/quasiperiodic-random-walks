# --- Required functions to generate a quasiperiodic lattice
#Función que nos genera un punto aleatorio en un cuadrado de semilado SL centrado en el origen.
function punto_Arbitrario_2D(SL::T) where {T<:Union{Float64, BigFloat}}
    Punto = Vector{T}(undef, 2) #Vector que contendrá las coordenadas del punto arbitrario

    x = rand() #Moneda al aire para determinar signo de la primera coordenada
    y = rand() #Moneda al aire para determinar signo de la segunda coordenada

    if (x > 0.5) && (y > 0.5)       #Primer cuadrante
        Punto[1] = rand()*SL
        Punto[2] = rand()*SL
    elseif (x > 0.5) && (y < 0.5)   #Cuarto cuadrante
        Punto[1] =  rand()*SL
        Punto[2] = -rand()*SL
    elseif (x < 0.5) && (y > 0.5)   #Segundo cuadrante
        Punto[1] = -rand()*SL
        Punto[2] =  rand()*SL
    elseif (x < 0.5) && (y < 0.5)   #Tercer cuadrante
        Punto[1] = -rand()*SL
        Punto[2] = -rand()*SL
    end

    return Punto
end

#Función que calcula el producto punto entre dos vectores 2D.
function prod_Punto(A::Vector{T1}, B::Vector{T2}) where {T1<:Union{Float64, BigFloat}, T2<:Union{Float64, BigFloat}}
    return A[1]*B[1] + A[2]*B[2]
end

#Función que genera el vector ortogonal de un vector en 2D.
function vector_Ortogonal(A::Vector{T}) where {T<:Union{Float64, BigFloat}}
    return [A[2], -A[1]]
end

#Función que determina, fijando los vectores estrella Ej y Ek, fijando los enteros Nj y Nk, y para algún conjunto de constantes alfa, los cuatros puntos de la red dual.
function cuatro_Regiones(
    J::Int64,                               #Indice del primer vector estrella
    K::Int64,                               #Indice del segundo vector estrella
    Nj::Int64,                              #Entero asociado a la recta ortogonal al j-ésimo vector estrella
    Nk::Int64,                              #Entero asociado a la recta ortogonal al j-ésimo vector estrella
    Vectores_Estrella::Vector{Vector{TVE}}, #Conjunto de vectores estrella
    Arreglo_Alfas::Vector{TAA}              #Conjunto de parámetros alpha asociados a los vectores estrella
    ) where {
    TVE<:Union{Float64, BigFloat}, 
    TAA<:Union{Float64, BigFloat}
    }
    #Verifica si los vectores a considerar son colineales, en cuyo caso manda un error
    if ((length(Vectores_Estrella) % 2 == 0) && (K == J + length(Vectores_Estrella)/2)) || ((length(Vectores_Estrella) % 2 == 0) && (J == K + length(Vectores_Estrella)/2))
        error("Los vectores Ej y Ek no pueden ser paralelos")
    else
        #Selecciona los dos vectores con los que se consigue la intersección en la malla generada por los vectores estrella que estamos considerando
        Ej = Vectores_Estrella[J]
        Ek = Vectores_Estrella[K]
        
        #Vectores ortogonales a los dos vectores previos
        EjOrt = vector_Ortogonal(Ej)
        EkOrt = vector_Ortogonal(Ek)
        
        #Valores asociados a las rectas ortogonales a cada vector Ej y Ek para tomar la intersección
        Factor_Ej = Nj + Arreglo_Alfas[J]
        Factor_Ek = Nk + Arreglo_Alfas[K]
        
        #Área que forman los dos vectores Ej y Ek
        AreaJK = Ej[1]*Ek[2] - Ej[2]*Ek[1]
        
        #Base de lo que será el primer vértice de alguna tesela en el espacio real del teselado cuasiperiódico. Este vértice se denomina t^{0} en la teoría
        Punto_Cero = Nj*Ej + Nk*Ek
        
        #Genera los términos asociados a la proyección del vector Ej y Ek con los demás vectores estrella, completando la definición de Punto_Cero
        for i in 1:length(Vectores_Estrella)
            if i == J || i == K
                nothing
            else
                Factor_Ei = (Factor_Ej/AreaJK)*(prod_Punto(EkOrt, Vectores_Estrella[i])) - (Factor_Ek/AreaJK)*(prod_Punto(EjOrt, Vectores_Estrella[i]))
                Punto_Cero += (floor(Factor_Ei - Arreglo_Alfas[i]))*Vectores_Estrella[i]
            end
        end
        
        #Obtiene los otros tres vértices asociados al punto t^{0}
        Punto_Uno = Punto_Cero - Ej
        Punto_Dos = Punto_Cero - Ej - Ek
        Punto_Tres = Punto_Cero - Ek
        
        return Punto_Cero, Punto_Uno, Punto_Dos, Punto_Tres
    end
end

#Función que dado un Punto, obtiene aproximadamente los enteros que forman el polígono que lo contiene.
function proyecciones_Pto_Direccion_Franjas(
    Punto::Vector{TP},                      #Coordenadas del punto en el plano alrededor del cual se busca construir la vecindad cuasiperiódica
    Promedios_Distancia::Vector{Float64},   #Conjunto de la separación promedio entre franjas ortogonales a cada vector estrella
    Vectores_Estrella::Vector{Vector{TVE}}  #Conjunto de vectores estrella
    ) where {
    TP<:Union{Float64, BigFloat},
    TVE<:Union{Float64, BigFloat}
    }
    #Arreglo en donde irán los números reales resultado de proyectar el Punto con los vectores estrella
    Arreglo_Proyeccion_Pto_Direccion_Franjas = Vector{TVE}(undef, length(Vectores_Estrella))
    
    #Para cada vector estrella, proyectamos el Punto sobre dicho vector y reescalamos con la separación entre las franjas cuasiperiódicas
    for i in 1:length(Vectores_Estrella)
        Proyeccion = prod_Punto(Punto, Vectores_Estrella[i]/norm(Vectores_Estrella[i]))/Promedios_Distancia[i]
        Arreglo_Proyeccion_Pto_Direccion_Franjas[i] = Proyeccion
    end
    
    return Arreglo_Proyeccion_Pto_Direccion_Franjas
end

#Función que genera los vértices de un arreglo cuasiperiódico asociados a la vecindad de un Punto arbitrario.
function generador_Vecindades_Vertices(
    Proyecciones::Vector{TP},               #Conjunto de reales, cuyo redondeo es la aproximación a los números enteros que generan la tesela que contiene al punto en el plano
    Vectores_Estrella::Vector{Vector{TVE}}, #Conjunto de vectores estrella
    Arreglo_Alfas::Vector{TAA},             #Conjunto de parámetros alpha asociados a los vectores estrella
    N::Int64                                #Margen de error asociado a los enteros aproximados para generar la tesela que contiene al punto en el plano
    ) where {
    TP<:Union{Float64, BigFloat},
    TVE<:Union{Float64, BigFloat},
    TAA<:Union{Float64, BigFloat}
    }
    #Arreglo que contendrá a los vértices asociados a cada combinación de vectores estrella (incluídos los generados al considerar el margen de error)
    Puntos_Red_Dual = Vector{Vector{TVE}}()
    
    #Cálculo de todas las posibles combinaciones de vectores estrella con los posibles números enteros correspondientes (y su margen de error)
    for i in 1:length(Vectores_Estrella)
        for j in i+1:length(Vectores_Estrella)
            #Consideramos el margen de error a cada número entero
            for n in -N:N
                for m in -N:N
                    #Vamos a dejar que el try ... catch se encargue de los casos en que los vectores estrella sean paralelos
                    try
                        #Obtengamos los vértices del arreglo considerando los vectores Ei y Ej con sus respectivos números enteros (y su margen de error)
                        t0, t1, t2, t3 = cuatro_Regiones(i, j, Int(round(Proyecciones[i]))+n, Int(round(Proyecciones[j]))+m, Vectores_Estrella, Arreglo_Alfas)
                        push!(Puntos_Red_Dual, t0)
                        push!(Puntos_Red_Dual, t1)
                        push!(Puntos_Red_Dual, t2)
                        push!(Puntos_Red_Dual, t3)
                    catch
                        nothing
                    end
                end
            end
            
        end
    end
    
    return Puntos_Red_Dual
end

#Función que genera una vecindad de la retícula cuasiperiódica alrededor de un punto dado
function region_Local_Voronoi(
    N::Int64,                               #Margen de error asociado a los enteros aproximados para generar la tesela que contiene al punto en el plano
    Promedios_Distancia::Vector{Float64},   #Conjunto de la separación promedio entre franjas ortogonales a cada vector estrella
    Vectores_Estrella::Vector{Vector{TVE}}, #Conjunto de vectores estrella
    Arreglo_Alfas::Vector{TAA},             #Conjunto de parámetros alpha asociados a los vectores estrella
    Punto::Vector{TP}                       #Coordenadas del punto en el plano alrededor del cual se busca construir la vecindad cuasiperiódica
    ) where {
    TVE<:Union{Float64, BigFloat},
    TAA<:Union{Float64, BigFloat},
    TP<:Union{Float64, BigFloat}
    }
    #Cálculo de las proyecciones del punto arbitrario con los vectores estrella
    Proyecciones = proyecciones_Pto_Direccion_Franjas(Punto, Promedios_Distancia, Vectores_Estrella)

    #Construcción de la vecindad del arreglo cuasiperiódico que contenga al punto arbitrario
    Puntos_Duales = generador_Vecindades_Vertices(Proyecciones, Vectores_Estrella, Arreglo_Alfas, N)
    
    return Puntos_Duales
end

#Función que nos regresa el centroide de un conjunto de rombos (paralelepípedo de cuatro vértices) dados sus vértices.
#"Vertices" es un arreglo con las coordenadas (X,Y) de los vértices de los polígonos. Cada 4 entradas corresponden a un mismo polígono.
function centroides(Vertices::Vector{Vector{TV}}) where {TV<:Union{Float64, BigFloat}}
    #Arreglo que contendrá las coordenadas de los centroides
    Centroides = Vector{Tuple{Float64, Float64}}(undef, Int(length(Vertices)/4)) #Se pone en Float64 debido a que el algoritmo de Enrique (Voronoi) sólo trabaja con ese formato
    
    #Diccionario que nos servirá después para, dado un centroide, nos regrese sus vértices
    Diccionario_Centroides = Dict{Tuple{Float64, Float64}, Tuple{Vector{TV}, Vector{TV}}}()
    
    #Cada cuatro entradas, calculamos el centroide que es el promedio de los cuatro vértices
    Contador_Tesela = 1 #Número de la tesela actual a la cual se le está calculando el centroide
    for i in 1:4:length(Vertices)
        X = (Vertices[i][1] + Vertices[i+1][1] + Vertices[i+2][1] + Vertices[i+3][1])/4
        Y = (Vertices[i][2] + Vertices[i+1][2] + Vertices[i+2][2] + Vertices[i+3][2])/4
        Centroide = (Float64(X), Float64(Y))
        
        Centroides[Contador_Tesela] = Centroide
        Diccionario_Centroides[Centroide] = ([Vertices[i][1], Vertices[i+1][1], Vertices[i+2][1], Vertices[i+3][1]], [Vertices[i][2], Vertices[i+1][2], Vertices[i+2][2], Vertices[i+3][2]])

        Contador_Tesela += 1
    end
    
    return Centroides, Diccionario_Centroides
end

#Función que nos regresa, dado un conjunto de centroides, los vértices de los polígonos que los generan. Emplea un diccionario para ello.
function centroides_A_Vertices(
    Centroides::Vector{Tuple{Float64, Float64}},                                            #Conjunto con las duplas (X, Y) de los centroides de interés
    Diccionario_Centroides::Dict{Tuple{Float64, Float64}, Tuple{Vector{TV}, Vector{TV}}}    #Diccionario que relaciona los centroides con los vértices del polígono que los generan
    ) where {TV<:Union{Float64, BigFloat}}

    Num_Teselas = length(Centroides);                       #Número de centroides de nuestro sistema
    Coordenadas_X = Vector{Vector{TV}}(undef, Num_Teselas); #Arreglo que contendrá las coordenadas X de las teselas
    Coordenadas_Y = Vector{Vector{TV}}(undef, Num_Teselas); #Arreglo que contendrá las coordenadas Y de las teselas

    Contador_Tesela = 1 #Contador que nos indica qué tesela estamos analizando en cada iteración
    for Centroide in Centroides
        Coordenadas_Tesela = Diccionario_Centroides[Centroide]

        Coordenadas_X[Contador_Tesela] = Coordenadas_Tesela[1]
        Coordenadas_Y[Contador_Tesela] = Coordenadas_Tesela[2]

        Contador_Tesela += 1
    end

    return collect(Iterators.flatten(Coordenadas_X)), collect(Iterators.flatten(Coordenadas_Y))
end

#Función que genera una vecindad circular de radio "Radius" alrededor del punto "APoint" de un sistema cuasiperiódico de simetría rotacional "NSides". Para este algoritmo es necesario conocer
#a priori el valor del margen de error "Error_Margin" asociado al valor del radio "Radius", para lo cual es posible usar la función beta_Calculation.
function quasiperiodic_Neighbourhood(
    NSides::Int64,                  #Simetría rotacional del sistema cuasiperiódico
    Error_Margin::Int64,            #Margen de error asociado a las aproximaciones de los números enteros correspondientes a los vectores estrella. Determina el radio de la vecindad
    Radius::Union{Int64, Float64},  #Radio de la vecindad circular a construir
    APoint::Vector{TP};             #Punto alrededor del cual se construye la vecindad circular
    Alpha_Value = 0.0               #Parámetro alpha. Es el mismo valor para todos los vectores estrella
    ) where {TP<:Union{Float64, BigFloat}}

    Star_Vectors = [[BigFloat(1),0]] #Arrangement that will contain the star vectors
    for i in 1:(NSides-1)
        push!(Star_Vectors, [cos((2*i)*pi/NSides), sin((2*i)*pi/NSides)]) #Vertices of the polygon with "NSides" sides
    end
    Alphas_Array = fill(Alpha_Value, NSides)           #Array with the alpha constants of the GDM
    Average_Distance_Stripes = fill(NSides/2, NSides)  #Array with the average spacing between stripes

    #We generate the local neighborhood around the Test_Point point
    Dual_Points = region_Local_Voronoi(Error_Margin, Average_Distance_Stripes, Star_Vectors, Alphas_Array, APoint)

    #Let's get the coordinates as tuples of the centroids and the dictionary that relates the centroid's coordinates with the polygons vertices' coordinates of the polygon that generate the centroid.
    Centroids, Centroids_Dictionary = centroides(Dual_Points)

    Cluster_Centroids = Vector{Tuple{Float64, Float64}}() #Array that will contain the coordinates of the centroid of the tiles inside the circular region
    for e in Centroids
        if norm([e[1], e[2]] - APoint) < Radius
            push!(Cluster_Centroids, e)
        end
    end

    #Let's get the X and Y coordinates of the vertices of the retained polygons in the quasiperiodic lattice
    X, Y = centroides_A_Vertices(Cluster_Centroids, Centroids_Dictionary)

    #Remove all the copies of a same vertex and keep only the lattice sites that are inside the circular neighborhood
    unique!(Dual_Points)

    Cluster_Sites = Vector{Vector{BigFloat}}() #Array that will contain only the lattice sites that are inside the circular neighbourhood
    for e in Dual_Points
        if norm(e - APoint) < Radius
            push!(Cluster_Sites, e)
        end
    end

    return X, Y, Cluster_Sites
end

struct edge
    P1::Vector{BigFloat}
    P2::Vector{BigFloat}
end

function is_Equal(Edge1, Edge2)
    if (Edge1.P1 == Edge2.P1) && (Edge1.P2 == Edge2.P2)
        return true
    elseif (Edge1.P1 == Edge2.P2) && (Edge1.P2 == Edge2.P1)
        return true
    else
        return false
    end
end
# --- Algorithm to generate a quasiperiodic lattice and the dictionary that relates the site of the lattice and the sites connected to that site
################################################################################################################
#                                     Parametros del teselado cuasiperiódico
################################################################################################################
NSides = 21 #Simetría rotacional del teselado
Radius = 36 #Radio de la vecindad circular deseada
β = 4 #Parámetro que determina el tamaño de la vecindad cuasiperiódica a construir
SL = 1e12 #Tamaño del semilado del cuadrado centrado en el origen alrededor del cual se va a buscar un punto aleatorio
APoint = punto_Arbitrario_2D(SL) #Punto alrededor del cual se va a construir la vecindad circular
################################################################################################################
#                                    Construcción del teselado cuasiperiódico
################################################################################################################
X_Coord_Site, Y_Coord_Site, Lattice_Sites = quasiperiodic_Neighbourhood(NSides, β, Radius, APoint) #Generate the tiles coordinates
################################################################################################################
#                               Construcción de las aristas únicas del teselado
################################################################################################################
Edge_Array = Vector{edge}()
for i in 1:4:length(X_Coord_Site)
    #Get the tile vertices coordinates X, Y in a close polygon form: V1->V2->V3->V4->V1
    XX = [X_Coord_Site[i] - APoint[1], X_Coord_Site[i+1] - APoint[1], X_Coord_Site[i+2] - APoint[1], X_Coord_Site[i+3] - APoint[1], X_Coord_Site[i] - APoint[1]]
    YY = [Y_Coord_Site[i] - APoint[2], Y_Coord_Site[i+1] - APoint[2], Y_Coord_Site[i+2] - APoint[2], Y_Coord_Site[i+3] - APoint[2], Y_Coord_Site[i] - APoint[2]]

    #Get the four sides of the tile getting V1-V2, V2-V3, V3-V4, V4-V1
    for j in 1:(length(XX) - 1)
        New_Edge = edge([XX[j], YY[j]], [XX[j+1], YY[j+1]]) #Define the edge that connect both vertices
        Add_Side = true #A key to decide if the new edge will be added or not

        #Check with all the previous accepted springs to see if we don't have it repeated
        for e in Edge_Array 
            if is_Equal(e, New_Edge)
                Add_Side = false #If repeated, then we don't accept the new edge and break the verification
                break
            end
        end

        #If after verification with all the previous side, there is no copy of this side, we add it to the array 
        if Add_Side == true
            push!(Edge_Array, New_Edge)
        end
    end
end
Lattice_Sites = [[X_Coord_Site[i], Y_Coord_Site[i]] - APoint for i in 1:length(X_Coord_Site)]
unique!(Lattice_Sites)
################################################################################################################
#                               Construcción del diccionario Sitio -> Sitios conectados
################################################################################################################
Conexiones = Dict{Int64, Vector{Int64}}()
for Site_Index in 1:length(Lattice_Sites)
    Site = Lattice_Sites[Site_Index]
    Edge_Indices = findall(x -> (x.P1 == Site) || (x.P2 == Site), Edge_Array)
    Connected_Indices = Vector{Int64}(undef, length(Edge_Indices))
    for i in 1:length(Edge_Indices)
        Edge_Index = Edge_Indices[i]
        if Edge_Array[Edge_Index].P1 == Site
            Connected_Index = findall(x -> x == Edge_Array[Edge_Index].P2, Lattice_Sites)
            if length(Connected_Index) != 1
                throw(error())
            end
            Connected_Indices[i] = Connected_Index[1]
        else
            Connected_Index = findall(x -> x == Edge_Array[Edge_Index].P1, Lattice_Sites)
            if length(Connected_Index) != 1
                throw(error())
            end
            Connected_Indices[i] = Connected_Index[1]
        end
    end
    Conexiones[Site_Index] = Connected_Indices
end